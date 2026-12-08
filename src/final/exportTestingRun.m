function exportTestingRun(directory, destination)
%EXPORTTESTINGRUN Export charts, summaries, sample predictions and metadata.
[records, metadata, dataset] = loadIndependentTestRun(directory);
plotIndependentTestRun(directory, destination);
exportEvaluationResults(records, destination);
finalInternal.writeJSON(fullfile(destination, "test-metadata.json"), metadata);
if ~isempty(fieldnames(dataset.Integrity))
    finalInternal.writeJSON(fullfile(destination, "dataset-integrity.json"), dataset.Integrity);
end
if ~isempty(dataset.Predictions)
    filenames = strings(metadata.BatchSize, 1);
    if ~isempty(dataset.Samples)
        filenames = dataset.Samples.Filename;
    end
    rows = testingPredictionTable(dataset.Predictions, filenames);
    writetable(rows, fullfile(destination, "individual-predictions.csv"));
end
end
