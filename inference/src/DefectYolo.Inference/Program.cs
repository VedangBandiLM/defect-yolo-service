using System.Net;
using DefectYolo.Inference;
using DefectYolo.Inference.Api;
using DefectYolo.Inference.Registry;
using Microsoft.Extensions.Hosting.WindowsServices;

// The inference service: see inference/README.md and docs/CONTRACT.md section 4.
//   DefectYolo.Inference.exe [--port 5181] [--data-root D:\models] [--bind 127.0.0.1] [--intra-op-threads 2]
// Runs as a console app, or as a Windows service when started by the service control manager.

var builder = WebApplication.CreateBuilder(new WebApplicationOptions
{
    Args = args,
    ContentRootPath = WindowsServiceHelpers.IsWindowsService() ? AppContext.BaseDirectory : null,
});

builder.Configuration.AddCommandLine(args, new Dictionary<string, string>
{
    ["--port"] = "Inference:Port",
    ["--data-root"] = "Inference:DataRoot",
    ["--bind"] = "Inference:Bind",
    ["--intra-op-threads"] = "Inference:IntraOpThreads",
    ["--max-concurrent"] = "Inference:MaxConcurrentPredictions",
});

builder.Services.AddWindowsService(o => o.ServiceName = "DefectYoloInference");
builder.Services.Configure<InferenceOptions>(builder.Configuration.GetSection(InferenceOptions.Section));
builder.Services.AddSingleton<ModelRegistry>();
builder.Services.AddHostedService<RegistryWarmup>();
builder.Services.ConfigureHttpJsonOptions(o => JsonFiles.Configure(o.SerializerOptions));

var listen = builder.Configuration.GetSection(InferenceOptions.Section).Get<InferenceOptions>() ?? new InferenceOptions();
builder.WebHost.ConfigureKestrel(k =>
{
    if (!IPAddress.TryParse(listen.Bind, out var address))
        throw new InvalidOperationException("Inference:Bind must be an IP address, not '" + listen.Bind + "'.");
    k.Listen(address, listen.Port);
    k.Limits.MaxRequestBodySize = listen.MaxPackageBytes;
    k.AddServerHeader = false;
});

var app = builder.Build();
app.UseJsonErrors();
app.MapInferenceApi();
app.Run();

/// <summary>Entry point, visible to the tests' WebApplicationFactory.</summary>
public partial class Program;
