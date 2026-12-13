function row = evaluateCandidate(store, y, subjects, rows, folds, config, repCache)
%EVALUATECANDIDATE Inner-fold out-of-fold logits and metrics for one config.
%   ROWS index the training partition inside the store; FOLDS partition
%   1:numel(ROWS). Only these rows are read. REPCACHE (containers.Map)
%   shares fitted LDA scores between candidates with the same representation.
started = tic;
yP = y(rows);
sP = subjects(rows);
K = numel(folds);
row = struct('Valid', false, 'Correct', NaN, 'FoldAccuracy', NaN(1, K), 'FoldAUC', NaN(1, K), ...
    'MeanAccuracy', NaN, 'StdAccuracy', NaN, 'MeanAUC', NaN, 'ClassifierParameters', NaN, ...
    'OOFLogits', NaN(numel(rows), 1), 'Seconds', NaN, 'FailureID', "", 'FailureReason', "");
try
    X = optlda.storeFeatures(store, config.Preprocessing);
    X = X(rows, :);
    repKey = jsonencode({config.Preprocessing, config.FeatureNormalization, config.LDA, config.FeatureFitting});
    for k = 1:K
        fit = folds(k).TrainIndices;
        val = folds(k).ValidationIndices;
        key = sprintf('%s#%d', repKey, k);
        if isKey(repCache, key)
            scores = repCache(key);
        else
            rep = optlda.fitRepresentation(X(fit, :), yP(fit), sP(fit), config);
            scores = struct('Train', rep.TrainingScores, 'Validation', optlda.projectFeatures(rep, X(val, :)));
            repCache(key) = scores;
        end
        mlp = optlda.trainMLP(scores.Train, yP(fit), sP(fit), config.MLP);
        logits = optlda.mlpLogits(mlp, scores.Validation);
        row.OOFLogits(val) = logits;
        row.FoldAccuracy(k) = mean((logits > 0) == yP(val));
        [~, row.FoldAUC(k)] = computeROC(yP(val), logits);
        row.ClassifierParameters = mlp.NumClassifierParameters;
    end
    row.Valid = all(isfinite(row.FoldAUC)) && all(isfinite(row.OOFLogits));
    row.Correct = nnz((row.OOFLogits > 0) == yP);
    row.MeanAccuracy = mean(row.FoldAccuracy);
    row.StdAccuracy = std(row.FoldAccuracy);
    row.MeanAUC = mean(row.FoldAUC);
catch cause
    if ~startsWith(cause.identifier, ["optlda:", "genderRecognition:"])
        rethrow(cause);
    end
    row.Valid = false;
    row.FailureID = string(cause.identifier);
    row.FailureReason = string(cause.message);
end
row.Seconds = toc(started);
end
