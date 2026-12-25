namespace DefectYolo.Inference.Registry;

/// <summary>Loads every model's active version in the background at start, so the first prediction does not wait.</summary>
public sealed class RegistryWarmup : BackgroundService
{
    private readonly ModelRegistry _registry;
    private readonly ILogger<RegistryWarmup> _log;

    public RegistryWarmup(ModelRegistry registry, ILogger<RegistryWarmup> log)
    {
        _registry = registry;
        _log = log;
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        await Task.Yield();
        try { await _registry.LoadActiveVersionsAsync(stoppingToken); }
        catch (OperationCanceledException) { }
        catch (Exception ex) { _log.LogError(ex, "Loading the active versions failed."); }
    }
}
