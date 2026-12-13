function result = fixedCV(store, y, subjects, spec, config)
%FIXEDCV Five-fold CV of one fixed configuration (no search).
%   The threshold of each outer fold is chosen by CONFIG.Threshold.Rule from
%   that fold's inner out-of-fold scores (training rows only). If CONFIG was
%   chosen with all training data, this estimate is selection-biased and is
%   reported only as a reference next to the nested estimate.
outer = createFolds(y, subjects, spec.OuterPartition);
folds = cell(numel(outer), 1);
for f = 1:numel(outer)
    rows = outer(f).TrainIndices;
    thresholdLogit = 0;
    if config.Threshold.Rule ~= "default"
        inner = createFolds(y(rows), subjects(rows), spec.InnerPartition);
        cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
        row = optlda.evaluateCandidate(store, y, subjects, rows, inner, config, cache);
        thresholdLogit = optlda.selectThreshold(y(rows), row.OOFLogits, config.Threshold.Rule);
    end
    fold = optlda.fitAndScore(store, y, subjects, rows, outer(f).ValidationIndices, config, thresholdLogit);
    fold.Fold = f;
    folds{f} = fold;
end
result = optlda.summarizeFolds(vertcat(folds{:}), y, subjects);
result.Configuration = config;
end
