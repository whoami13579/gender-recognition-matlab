function pages = modelPages(info, pipelines, independent)
%MODELPAGES Present verified frozen model metadata and available test timings.
arguments
    info
    pipelines
    independent = []
end
methods = [pipelines.Method];
s = demoPresentation.style(methods);
stats = info.Summary;
scopes = ["Classifier", "Full pipeline"];
sizeKiB = stats.ModelBytes / 1024;
parameters = [stats.NumClassifierParameters, stats.CombinedParameterCount];
times = [stats.ClassifierFitMs, stats.PipelineFitMs];
metrics = table(s.Names.', stats.NumFeatures, stats.NumClassifierParameters, stats.CombinedParameterCount, ...
    stats.ModelBytes, stats.PipelineFitMs, repmat("Verified", numel(methods), 1), 'VariableNames', ...
    {'Method', 'Features', 'Classifier params', 'Combined params', 'MAT bytes', 'Pipeline fit ms', 'Status'});
scope = "Course-profile training dataset";
if info.Synthetic
    scope = "Synthetic fixture training dataset";
end
note = scope + " (" + info.NumTrainingSamples + " images) | " + height(stats) + " verified frozen models";
pages = [demoPresentation.page("Model size and complexity", [1 3], @drawSizes, ...
    "Combined count includes projection, normalization and classifier parameters.", metrics), ...
    demoPresentation.page("Training time", [1 1], @(ax) demoPresentation.methodBars(ax, times, ...
    "Median in-memory fit (ms)", [], scopes, [], methods), ...
    "Fit time per in-memory run | " + info.Benchmark.NumRepeats + " repeats | " + info.Benchmark.WarmupRuns + " warm-ups")];
if isfield(info,'TrainingStats')
    note = demoPresentation.trainingSummary(info.TrainingStats) + " | " + height(stats) + " verified frozen models";
end
pages = demoPresentation.withProvenance(pages, "Final full-training models", note);
if isempty(independent) || independent.Status ~= "complete"
    pages(end+1) = demoPresentation.page("Frozen-model inference", [0 0], [], ...
        "Unavailable — no compatible completed independent evaluation is selected.");
else
    measured = [independent.Summary.ClassifierBatchMs, independent.Summary.PipelineBatchMs];
    stage = independent.Context;
    evaluation = independent.NumEvaluationSamples + " evaluated images | frozen final models";
    pages(end+1) = demoPresentation.page("Frozen-model inference", [1 1], ...
        @(ax) demoPresentation.methodBars(ax, measured, "Median in-memory batch inference (ms)", [], scopes, ...
        [], [independent.Records.Method]), ...
        evaluation + " | one in-memory batch.");
    pages(end) = demoPresentation.withProvenance(pages(end), stage, note);
end
settings = strings(0, 3);
for k = 1:numel(pipelines)
    for stage = ["Preprocessing", "Projection", "Classifier"]
        cfg = pipelines(k).Configuration.(stage);
        for field = string(fieldnames(cfg)).'
            settings(end+1, :) = [s.Names(k), stage + "." + field, string(jsonencode(cfg.(field)))]; %#ok<AGROW>
        end
    end
end
pages(end+1) = demoPresentation.page("Frozen settings", [0 0], [], note, ...
    array2table(settings, 'VariableNames', {'Method', 'Setting', 'Value'}));
pages(end+1) = demoPresentation.page("Training provenance", [0 0], [], [note; ...
    "Source revision: " + info.Revision; "Frozen UTC: " + info.FrozenUTC; ...
    "Training completed UTC: " + info.CompletedUTC; "Configuration source: " + info.Selection; ...
    "Model manifest SHA-256: " + info.ManifestSHA256; "Local bundle: " + info.OutputDirectory]);

    function drawSizes(ax)
        demoPresentation.methodBars(ax(1), stats.NumFeatures, "Feature dimensions", [], [], [], methods);
        demoPresentation.methodBars(ax(2), parameters, "Fitted parameters", [], ["Classifier", "Combined"], [], methods);
        demoPresentation.methodBars(ax(3), sizeKiB, "Model file size (KiB)", [], [], [], methods);
    end
end
