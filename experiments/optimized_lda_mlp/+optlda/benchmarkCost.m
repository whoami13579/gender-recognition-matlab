function cost = benchmarkCost(images, y, subjects, finalConfig, thresholdLogit)
%BENCHMARKCOST Fit and inference time from raw images, original vs optimized.
%   Both models are timed in the same process with the project's
%   benchmarkOperation (2 warm-up runs, 5 measured repeats; medians).
%   Fits use all training images; inference uses a fixed batch of 40.
bench = struct('WarmupRuns', 2, 'NumRepeats', 5);
batch = images(1:min(40, numel(images)));
original = optlda.originalConfig();
configs = {original, finalConfig};
thresholds = [0, thresholdLogit];
names = ["original", "optimized"];
for k = 1:2
    config = configs{k};
    fitOperation = @() optlda.fitModel(optlda.preprocess(images, config.Preprocessing), ...
        y, subjects, config, thresholds(k));
    [fitTiming, model] = benchmarkOperation(fitOperation, bench);
    options = bench;
    options.BatchSize = numel(batch);
    inferenceTiming = benchmarkOperation(@() optlda.predictImages(model, batch), options);
    cost.(names(k)) = struct('FitTiming', fitTiming, 'InferenceTiming', inferenceTiming, ...
        'Parameters', model.Parameters, 'FitSamples', numel(y), 'InferenceBatch', numel(batch));
end
end
