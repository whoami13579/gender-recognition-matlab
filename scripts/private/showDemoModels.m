function showDemoModels(info, pipelines, displayResults)
fprintf('\n%s | verified | revision %s | trained %s | %d images\nLocal bundle: %s\n', ...
    info.Context, info.Revision, info.CompletedUTC, info.NumTrainingSamples, info.OutputDirectory);
fprintf('Selection provenance: %s\n', info.Selection);
if displayResults
    disp(info.Summary);
    fprintf('Fit time is the median of %d repeats after %d warm-ups (in-memory fit).\n', ...
        info.Benchmark.NumRepeats, info.Benchmark.WarmupRuns);
    fprintf('Combined = projection + normalization + classifier scalars. MAT bytes measure serialized files.\n');
    for k = 1:numel(pipelines)
        fprintf('%s frozen settings\n', pipelines(k).Method);
        optionsBlock = pipelines(k).Configuration;
        for section = string(fieldnames(optionsBlock)).'
            fprintf('  %s: %s\n', section, jsonencode(optionsBlock.(section)));
        end
    end
    fprintf('Baseline, nested outer fits, and final full-training settings can differ.\n');
end
end
