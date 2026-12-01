function showDemoCV(run, mode, foldDetails, verbosity)
if strlength(run.OutputDirectory) == 0
    fprintf('No compatible %s CV run. Set %sRun to its local directory.\n', ...
        mode, upper(extractBefore(mode, 2)) + extractAfter(mode, 1));
    return
end
if verbosity == "summary"
    s = run.Summary;
    fprintf('%s | complete | %d outer folds\n', run.Context, numel(run.Folds));
    fprintf('%s\n', strjoin(s.Method + " " + compose("%.2f%%", 100*s.MeanAccuracy) + ...
        " / AUC " + compose("%.3f", s.MeanAUC), " | "));
    if foldDetails
        disp(foldTable(run.Records));
    end
    return
end
fprintf('\n%s | %s | revision %s | %s\nLocal run: %s\n', ...
    run.Context, run.Status, run.Metadata.RepositoryCommit, run.Metadata.TimestampUTC, run.OutputDirectory);
fprintf(['Accuracy and AUC use unweighted fold means and sample SD. ' ...
    'SD describes fold variation.\n']);
s = run.Summary;
disp(table(s.Method, 100*s.MeanAccuracy, 100*s.StdAccuracy, s.MeanAUC, s.StdAUC, ...
    'VariableNames', {'Method','AccuracyPct','AccuracySDPct','AUC','AUCSD'}));
disp(table(s.Method, s.FeaturesRange, s.ClassifierParametersRange, s.ProjectionParametersRange, ...
    s.NormalizationParametersRange, s.CombinedParametersRange, ...
    'VariableNames', {'Method','ReducedFeatures','Classifier','Projection','Normalization','Combined'}));
rows = run.Records;
batch = arrayfun(@(row) row.NumEvaluationSamples, rows);
fprintf('Mean fold medians in ms. Inference is in memory (batch sizes: %s).\n', ...
    strjoin(string(unique(batch)), ', '));
disp(table(s.Method, 1000*s.MeanMedianClassifierFitSeconds, 1000*s.MeanMedianPipelineFitSeconds, ...
    1000*s.MeanMedianClassifierInferenceSeconds, 1000*s.MeanMedianPipelineInferenceSeconds, ...
    'VariableNames', {'Method','ClassifierFitMs','PipelineFitMs','ClassifierBatchMs','PipelineBatchMs'}));
curves = run.MeanROC;
if all(arrayfun(@(curve) isequal(curve.FPR, curves(1).FPR) && ...
        isequal(curve.TPR, curves(1).TPR), curves))
    fprintf('The four mean ROC curves coincide at their measured coordinates.\n');
end
if foldDetails
    disp(foldTable(rows));
end
if verbosity == "debug"
    fprintf('Decoded dataset SHA-256: %s\n', run.Metadata.Dataset.DecodedSHA256);
    disp(run.Config);
    disp(run.Metadata);
end
end

function details = foldTable(rows)
details = table([rows.Method].', [rows.FoldNumber].', [rows.NumEvaluationSamples].', ...
    100*[rows.Accuracy].', [rows.AUC].', ...
    'VariableNames', {'Method','Fold','BatchSize','AccuracyPct','AUC'});
for name = ["NumFeatures","NumClassifierParameters","NumProjectionParameters", ...
        "NumNormalizationParameters","CombinedParameterCount"]
    details.(name) = [rows.(name)].';
end
for scope = ["Classifier","Pipeline"]
    details.(scope + "FitMs") = 1000 * arrayfun(@(r) r.Timing.Training.(scope).MedianSeconds, rows(:));
    details.(scope + "BatchMs") = 1000 * arrayfun(@(r) r.Timing.Inference.(scope).MedianSeconds, rows(:));
end
end
