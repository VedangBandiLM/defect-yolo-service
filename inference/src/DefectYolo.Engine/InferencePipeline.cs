using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace DefectYolo.Engine
{
    /// <summary>One crop waiting for inference. The loader runs on the worker thread (file replay); a host
    /// that already holds the pixels sets Image instead.</summary>
    public sealed class InferenceRequest
    {
        public string ItemId { get; set; }
        /// <summary>Free text naming where the image came from, such as a camera or a folder.</summary>
        public string Source { get; set; }
        public string Path { get; set; }
        public string GroundTruth { get; set; }
        public GrayImage Image { get; set; }
        public Func<GrayImage> Loader { get; set; }
        /// <summary>Anything the host wants back with the result.</summary>
        public object Tag { get; set; }
        public long Sequence { get; internal set; }
        internal long SubmitTimestamp;
    }

    public sealed class PipelineSnapshot
    {
        public long Submitted { get; set; }
        public long Accepted { get; set; }
        public long Skipped { get; set; }
        public long Completed { get; set; }
        public long Ok { get; set; }
        public long Uncertain { get; set; }
        public long Errors { get; set; }
        public int QueueDepth { get; set; }
        public int MaxQueueDepth { get; set; }
        public int Capacity { get; set; }
        public int Workers { get; set; }
        public long HandlerFailures { get; set; }
        /// <summary>True when at least one item was skipped because the queue was full.</summary>
        public bool Overloaded => Skipped > 0;
    }

    /// <summary>
    /// Bounded producer/consumer queue in front of the engine. TrySubmit never blocks: when the queue is
    /// full the item is reported as Skipped at once, so a burst cannot grow memory or delay without limit.
    /// Every submitted item produces exactly one Completed event:
    /// Ok, Uncertain, Error or Skipped. Completed is raised on a worker thread.
    /// </summary>
    public sealed class InferencePipeline : IDisposable
    {
        private readonly DefectInferenceEngine _engine;
        private readonly BlockingCollection<InferenceRequest> _queue;
        private readonly CancellationTokenSource _cts = new CancellationTokenSource();
        private Task[] _workers = new Task[0];
        private Task _completion;
        private long _sequence, _submitted, _accepted, _skipped, _completed, _ok, _uncertain, _errors, _handlerFailures;
        private int _maxDepth;

        public int Capacity { get; }
        public int WorkerCount { get; }
        public event Action<InferenceResult> Completed;
        /// <summary>
        /// What a worker does with a loaded image (image, item id, ground truth); default DefectInferenceEngine.Infer.
        /// It must not throw (return an Error result).
        /// </summary>
        public Func<GrayImage, string, string, InferenceResult> Processor { get; set; }

        public InferencePipeline(DefectInferenceEngine engine, int capacity = 64, int workers = 1)
        {
            if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity));
            if (workers < 1 || workers > 64) throw new ArgumentOutOfRangeException(nameof(workers));
            _engine = engine ?? throw new ArgumentNullException(nameof(engine));
            Capacity = capacity;
            WorkerCount = workers;
            _queue = new BlockingCollection<InferenceRequest>(new ConcurrentQueue<InferenceRequest>(), capacity);
        }

        public void Start()
        {
            if (_workers.Length > 0) throw new InvalidOperationException("Already started.");
            _workers = new Task[WorkerCount];
            for (int i = 0; i < WorkerCount; i++)
            {
                int id = i + 1;
                _workers[i] = Task.Factory.StartNew(() => WorkerLoop(id), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            }
            _completion = Task.WhenAll(_workers);
        }

        /// <summary>Queues the request, or reports it as Skipped when the queue is full or closed. Never blocks.</summary>
        public bool TrySubmit(InferenceRequest request)
        {
            if (request == null) throw new ArgumentNullException(nameof(request));
            // Without workers an accepted item would never produce its result: refuse instead of losing it.
            if (_workers.Length == 0) throw new InvalidOperationException("Call Start() before submitting.");
            request.Sequence = Interlocked.Increment(ref _sequence);
            request.SubmitTimestamp = Stopwatch.GetTimestamp();
            Interlocked.Increment(ref _submitted);
            bool added;
            try { added = !_queue.IsAddingCompleted && _queue.TryAdd(request, 0); }
            catch (InvalidOperationException) { added = false; }
            if (!added)
            {
                Interlocked.Increment(ref _skipped);
                Raise(SkippedResult(request, _queue.IsAddingCompleted ? "pipeline stopped" : "queue full (" + Capacity + " waiting)"));
                return false;
            }
            Interlocked.Increment(ref _accepted);
            int depth = _queue.Count;
            int seen;
            while (depth > (seen = Volatile.Read(ref _maxDepth)) && Interlocked.CompareExchange(ref _maxDepth, depth, seen) != seen) { }
            return true;
        }

        /// <summary>No more submissions; workers finish what is queued. Await Completion afterwards.</summary>
        public void CompleteAdding() => _queue.CompleteAdding();

        /// <summary>Completes when every worker has finished (after CompleteAdding or Stop). The same task on every call.</summary>
        public Task Completion => _completion ?? throw new InvalidOperationException("The pipeline was never started.");

        /// <summary>Stops now: items still queued are reported as Skipped ("pipeline stopped").</summary>
        public void Stop()
        {
            _queue.CompleteAdding();
            _cts.Cancel();
            try { Task.WaitAll(_workers, TimeSpan.FromSeconds(30)); } catch (AggregateException) { }
            while (_queue.TryTake(out var left))
            {
                Interlocked.Increment(ref _skipped);
                Raise(SkippedResult(left, "pipeline stopped before processing"));
            }
        }

        public PipelineSnapshot Snapshot() => new PipelineSnapshot
        {
            Submitted = Interlocked.Read(ref _submitted),
            Accepted = Interlocked.Read(ref _accepted),
            Skipped = Interlocked.Read(ref _skipped),
            Completed = Interlocked.Read(ref _completed),
            Ok = Interlocked.Read(ref _ok),
            Uncertain = Interlocked.Read(ref _uncertain),
            Errors = Interlocked.Read(ref _errors),
            QueueDepth = _queue.Count,
            MaxQueueDepth = Volatile.Read(ref _maxDepth),
            Capacity = Capacity,
            Workers = WorkerCount,
            HandlerFailures = Interlocked.Read(ref _handlerFailures),
        };

        private void WorkerLoop(int workerId)
        {
            try
            {
                foreach (var request in _queue.GetConsumingEnumerable(_cts.Token))
                {
                    long start = Stopwatch.GetTimestamp();
                    double waitMs = ToMs(start - request.SubmitTimestamp);
                    InferenceResult result;
                    GrayImage image = request.Image;
                    double loadMs = 0;
                    string loadError = null;
                    if (image == null)
                    {
                        var sw = Stopwatch.StartNew();
                        try
                        {
                            image = request.Loader != null ? request.Loader() : null;
                            if (image == null) loadError = "no image and no loader";
                        }
                        catch (Exception ex) { loadError = "loading failed: " + ex.GetType().Name + ": " + ex.Message; }
                        loadMs = sw.Elapsed.TotalMilliseconds;
                    }
                    result = loadError != null ? InferenceResult.Failed(request.ItemId, loadError) : (Processor ?? _engine.Infer)(image, request.ItemId, request.GroundTruth);
                    if (loadError != null)
                    {
                        result.GroundTruth = request.GroundTruth;
                        result.ModelName = _engine.Manifest.Name;
                        result.Task = _engine.Manifest.Task;
                    }
                    result.Source = request.Source;
                    result.Path = request.Path;
                    result.Sequence = request.Sequence;
                    result.WorkerId = workerId;
                    result.Tag = request.Tag;
                    result.Timings.QueueWaitMs = waitMs;
                    result.Timings.LoadMs = loadMs;
                    result.Timings.EndToEndMs = ToMs(Stopwatch.GetTimestamp() - request.SubmitTimestamp);

                    Interlocked.Increment(ref _completed);
                    if (result.Status == InferenceStatus.Ok) Interlocked.Increment(ref _ok);
                    else if (result.Status == InferenceStatus.Uncertain) Interlocked.Increment(ref _uncertain);
                    else Interlocked.Increment(ref _errors);
                    Raise(result);
                }
            }
            catch (OperationCanceledException) { }
        }

        private InferenceResult SkippedResult(InferenceRequest r, string why) => new InferenceResult
        {
            ItemId = r.ItemId,
            Source = r.Source,
            Path = r.Path,
            GroundTruth = r.GroundTruth,
            Sequence = r.Sequence,
            Tag = r.Tag,
            Status = InferenceStatus.Skipped,
            Error = "skipped: " + why,
            ModelName = _engine.Manifest.Name,
            Task = _engine.Manifest.Task,
        };

        private void Raise(InferenceResult result)
        {
            var handler = Completed;
            if (handler == null) return;
            try { handler(result); }
            catch { Interlocked.Increment(ref _handlerFailures); }
        }

        private static double ToMs(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;

        public void Dispose()
        {
            Stop();
            _cts.Dispose();
            _queue.Dispose();
        }
    }
}
