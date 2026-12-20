function run_supplementary_experiments(trainingPath, baselineRunDir, outputDir)
%RUN_SUPPLEMENTARY_EXPERIMENTS Report supplements: fixed PCA dimension and BCE vs MSE.
%   RUN_SUPPLEMENTARY_EXPERIMENTS(TRAININGPATH, BASELINERUNDIR, OUTPUTDIR)
%   must run in a clean checkout of commit e77193c after setup, with this
%   folder on the MATLAB path (see README.md). It uses only the public
%   functions of that commit and does not change them.
%
%   1. PCA dimension: PCA + Bayes and PCA + MLP with K = 10, 20, 40 on the
%      five grouped outer folds of the baseline run. Every other setting is
%      the baseline configuration.
%   2. Loss function: BCE, mean squared error (MSE) and half-scaled MSE on
%      sigmoid outputs, for PCA (K = 40) + MLP and LDA + MLP. All three use
%      the same folds, projection, standardization, initialization, batch
%      order and hyperparameters. The BCE branch calls the production
%      objective and must reproduce fitMLP exactly.
%
%   OUTPUTDIR receives aggregate CSV and JSON files only: no images, file
%   names, subject IDs or local paths.
arguments
    trainingPath (1,1) string
    baselineRunDir (1,1) string
    outputDir (1,1) string
end
expectedCommit = "e77193ca82ef12658e2636ea34ad7440eecc4e88";
expectedDataset = "e5d3693ec088b9d6637d1a7bfa705f1fc888739acae4e2ac57a889e4e9e7d771";

% Code provenance: the functions on the path must be commit e77193c, unmodified.
codeRoot = string(fileparts(which('setup')));
commit = gitOutput(codeRoot, "rev-parse HEAD");
assert(commit == expectedCommit, 'Code checkout is %s, expected %s.', commit, expectedCommit);
dirty = gitOutput(codeRoot, "status --porcelain -- src scripts setup.m");
assert(dirty == "", 'Tracked code differs from e77193c:\n%s', dirty);
maxNumCompThreads(6);

% Data and folds: dataset B and the exact outer folds of the baseline run.
baseline = loadCrossValidationRun(baselineRunDir);
assert(string(baseline.Metadata.RepositoryCommit) == expectedCommit, 'The baseline run used another commit.');
[images, y, subjects, samples] = loadDataset(trainingPath);
fingerprint = string(fingerprintDecodedDataset(images, samples));
assert(fingerprint == expectedDataset && fingerprint == string(baseline.Metadata.Dataset.DecodedSHA256), ...
    'The training images are not dataset B.');
[folds, partition] = createFolds(y, subjects, baseline.Config.Partition);
assert(isequal(folds, baseline.Folds) && isequal(partition.SampleToFold, baseline.Partition.SampleToFold), ...
    'The folds differ from the baseline run.');
cfg = pipelineConfig(baseline.Config.Pipeline);
reference = readtable(fullfile(baselineRunDir, 'fold-details.csv'), 'TextType', 'string');
numFolds = numel(folds);

checks = struct();
checks.GradientRelativeError = gradientChecks(cfg.MLP.L2Regularization);
assert(all(cell2mat(struct2cell(checks.GradientRelativeError)) < 1e-7), 'An analytic gradient disagrees with finite differences.');

% Experiment 1: fixed PCA dimension.
dims = [10 20 40];
pcaMethods = ["pca-bayes" "pca-mlp"];
pcaRows = table();
maxBaselineDifference = 0;
for f = 1:numFolds
    tr = folds(f).TrainIndices;
    va = folds(f).ValidationIndices;
    for method = pcaMethods
        for K = dims
            c = cfg;
            c.PCA = struct('NumComponents', K);
            pipeline = fitPipeline(images(tr), y(tr), method, c);
            assert(pipeline.Projection.NumFeatures == K, 'PCA kept %d components, expected %d.', ...
                pipeline.Projection.NumFeatures, K);
            [labels, scores] = predictPipeline(pipeline, images(va));
            metrics = evaluateClassification(y(va), labels, scores);
            pcaRows = [pcaRows; table(method, K, f, metrics.Accuracy, metrics.AUC, metrics.NumCorrect, ...
                pipeline.Projection.RetainedExplainedVariance, pipeline.Parameters.NumClassifierParameters, ...
                pipeline.Parameters.CombinedParameterCount, 'VariableNames', {'Method', 'K', 'Fold', ...
                'Accuracy', 'AUC', 'NumCorrect', 'RetainedExplainedVariance', 'ClassifierParameters', ...
                'CombinedParameters'})]; %#ok<AGROW>
            if K == 40
                maxBaselineDifference = max(maxBaselineDifference, ...
                    baselineDifference(reference, method, f, metrics.Accuracy, metrics.AUC));
            end
        end
    end
    fprintf('PCA dimension fold %d/%d done\n', f, numFolds);
end
assert(maxBaselineDifference < 1e-12, 'K = 40 does not reproduce the baseline run.');
checks.PCA40MaxDifferenceFromBaseline = maxBaselineDifference;

% Experiment 2: loss function.
features = ["PCA-40" "LDA"];
featureMethods = ["pca-mlp" "lda-mlp"];
losses = ["BCE" "MSE" "HalfMSE"];
lossScales = [NaN 1 0.5];
lossRows = table();
curves = zeros(cfg.MLP.MaxEpochs + 1, numFolds, numel(features), numel(losses));
trainAccuracy = curves;
maxProductionDifference = 0;
maxLossBaselineDifference = 0;
for f = 1:numFolds
    tr = folds(f).TrainIndices;
    va = folds(f).ValidationIndices;
    prep = fitPreprocessor(images(tr), cfg.Preprocessing);
    Xtr = transformImages(prep, images(tr));
    Xva = transformImages(prep, images(va));
    for j = 1:numel(features)
        if features(j) == "PCA-40"
            projection = fitPCA(Xtr, cfg.PCA);
            Ztr = transformPCA(projection, Xtr);
            Zva = transformPCA(projection, Xva);
        else
            projection = fitLDA(Xtr, y(tr), cfg.LDA);
            Ztr = transformLDA(projection, Xtr);
            Zva = transformLDA(projection, Xva);
        end
        production = fitMLP(Ztr, y(tr), cfg.MLP);
        [~, productionLogits] = predictMLP(production, Zva);
        % Shared standardization from the production fit.
        xtr = (Ztr - production.StandardizationMean) ./ production.StandardizationScale;
        xva = (Zva - production.StandardizationMean) ./ production.StandardizationScale;
        bceLogits = [];
        for k = 1:numel(losses)
            [w, b, history, accuracy] = trainNetwork(xtr, y(tr), production.Options, losses(k), lossScales(k));
            logits = mlpInternal.forward(xva, w, b);
            if losses(k) == "BCE"
                maxProductionDifference = max([maxProductionDifference, ...
                    max(abs(logits - productionLogits)), ...
                    max(abs(history - production.TrainingLossHistory))]);
                bceLogits = logits;
            end
            [~, auc] = computeROC(y(va), logits);
            validationAccuracy = mean((logits > 0) == y(va));
            if losses(k) == "BCE"
                maxLossBaselineDifference = max(maxLossBaselineDifference, ...
                    baselineDifference(reference, featureMethods(j), f, validationAccuracy, auc));
            end
            curves(:, f, j, k) = history;
            trainAccuracy(:, f, j, k) = accuracy;
            lossRows = [lossRows; table(features(j), losses(k), f, validationAccuracy, auc, ...
                nnz((logits > 0) == y(va)), accuracy(1), accuracy(end), history(1), history(end), ...
                nnz((logits > 0) ~= (bceLogits > 0)), 'VariableNames', {'Features', 'Loss', 'Fold', ...
                'Accuracy', 'AUC', 'NumCorrect', 'InitialTrainAccuracy', 'FinalTrainAccuracy', ...
                'InitialDataLoss', 'FinalDataLoss', 'LabelsDifferentFromBCE'})]; %#ok<AGROW>
        end
    end
    fprintf('Loss comparison fold %d/%d done\n', f, numFolds);
end
assert(maxProductionDifference < 1e-10, 'The BCE branch does not reproduce fitMLP.');
assert(maxLossBaselineDifference < 1e-12, 'The BCE branch does not reproduce the baseline run.');
checks.BCEMaxDifferenceFromFitMLP = maxProductionDifference;
checks.BCEMaxDifferenceFromBaseline = maxLossBaselineDifference;

% Aggregates.
if ~isfolder(outputDir)
    mkdir(outputDir);
end
writetable(pcaRows, fullfile(outputDir, 'pca-dimension-folds.csv'));
writetable(summarize(pcaRows, ["Method" "K"], ["RetainedExplainedVariance" "ClassifierParameters" ...
    "CombinedParameters"]), fullfile(outputDir, 'pca-dimension-summary.csv'));
writetable(lossRows, fullfile(outputDir, 'loss-comparison-folds.csv'));
writetable(summarize(lossRows, ["Features" "Loss"], ["InitialTrainAccuracy" "FinalTrainAccuracy" ...
    "InitialDataLoss" "FinalDataLoss" "LabelsDifferentFromBCE"]), fullfile(outputDir, 'loss-comparison-summary.csv'));
curveRows = table();
for j = 1:numel(features)
    for k = 1:numel(losses)
        curveRows = [curveRows; table(repmat(features(j), size(curves, 1), 1), ...
            repmat(losses(k), size(curves, 1), 1), (0:size(curves, 1) - 1).', ...
            mean(curves(:, :, j, k), 2), mean(trainAccuracy(:, :, j, k), 2), ...
            'VariableNames', {'Features', 'Loss', 'Epoch', 'MeanDataLoss', 'MeanTrainAccuracy'})]; %#ok<AGROW>
    end
end
writetable(curveRows, fullfile(outputDir, 'loss-curves.csv'));

runDir = char(strip(strip(baselineRunDir, 'right', '/'), 'right', '\'));
[~, runID] = fileparts(runDir);
metadata = struct( ...
    'GeneratedUTC', string(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z''')), ...
    'CodeCommit', commit, 'CodeTrackedTreeClean', true, ...
    'MATLABVersion', string(version), 'ComputeThreads', maxNumCompThreads, ...
    'Dataset', struct('Label', "B", 'DecodedSHA256', fingerprint, 'NumImages', numel(y), ...
        'ClassCounts', [nnz(y == 0) nnz(y == 1)]), ...
    'BaselineRun', string(runID), 'Partition', baseline.Config.Partition, ...
    'PipelineConfiguration', cfg, ...
    'LossDefinitions', struct( ...
        'BCE', "mean(-y*log(p) - (1-y)*log(1-p)); production mlpInternal.batchObjective", ...
        'MSE', "mean((p - y).^2), p = sigmoid(t)", ...
        'HalfMSE', "0.5*mean((p - y).^2), p = sigmoid(t)", ...
        'Regularization', "plus (lambda/2)*sum of squared weights (no biases) for every loss"), ...
    'Checks', checks);
fid = fopen(fullfile(outputDir, 'run-metadata.json'), 'w', 'n', 'UTF-8');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(metadata, 'PrettyPrint', true));
disp(readtable(fullfile(outputDir, 'pca-dimension-summary.csv')));
disp(readtable(fullfile(outputDir, 'loss-comparison-summary.csv')));
fprintf('All checks passed. Commit %s, dataset %s.\n', commit, fingerprint);
end

function cfg = pipelineConfig(cfg)
% JSON decoding returns column sizes and char text; restore the pipeline types.
cfg.Preprocessing.ImageSize = reshape(cfg.Preprocessing.ImageSize, 1, []);
cfg.Preprocessing.IntensityScaling = string(cfg.Preprocessing.IntensityScaling);
cfg.Preprocessing.OutputType = string(cfg.Preprocessing.OutputType);
cfg.Bayes.CovarianceType = string(cfg.Bayes.CovarianceType);
cfg.Bayes.PriorType = string(cfg.Bayes.PriorType);
cfg.MLP.Activation = string(cfg.MLP.Activation);
cfg.MLP.HiddenLayerSizes = reshape(cfg.MLP.HiddenLayerSizes, 1, []);
end

function difference = baselineDifference(reference, method, fold, accuracy, auc)
row = reference(reference.Method == method & reference.FoldNumber == fold, :);
assert(height(row) == 1, 'Missing baseline record for %s fold %d.', method, fold);
difference = max(abs(row.Accuracy - accuracy), abs(row.AUC - auc));
end

function [weights, biases, lossHistory, accuracyHistory] = trainNetwork(x, labels, options, lossName, lossScale)
% Same initialization, batch order and momentum updates as fitMLP.
lambda = options.L2Regularization;
if lossName == "BCE"
    objective = @(xb, yb, w, b) mlpInternal.batchObjective(xb, yb, w, b, lambda);
else
    objective = @(xb, yb, w, b) squaredErrorObjective(xb, yb, w, b, lambda, lossScale);
end
N = size(x, 1);
layers = [size(x, 2) options.HiddenLayerSizes 1];
stream = RandStream(char(options.RandomStream), 'Seed', options.RandomSeed);
[weights, biases] = mlpInternal.initialize(layers, stream);
weightVelocity = cellfun(@(W) zeros(size(W)), weights, 'UniformOutput', false);
biasVelocity = cellfun(@(v) zeros(size(v)), biases, 'UniformOutput', false);
lossHistory = zeros(options.MaxEpochs + 1, 1);
accuracyHistory = zeros(size(lossHistory));
lossHistory(1) = objective(x, labels, weights, biases);
accuracyHistory(1) = mean((mlpInternal.forward(x, weights, biases) > 0) == labels);
batchSize = min(options.BatchSize, N);
for epoch = 1:options.MaxEpochs
    order = randperm(stream, N);
    for first = 1:batchSize:N
        batch = order(first:min(first + batchSize - 1, N));
        [~, ~, weightGradients, biasGradients] = objective(x(batch, :), labels(batch), weights, biases);
        for layer = 1:numel(weights)
            weightVelocity{layer} = options.Momentum * weightVelocity{layer} ...
                - options.LearningRate * weightGradients{layer};
            biasVelocity{layer} = options.Momentum * biasVelocity{layer} ...
                - options.LearningRate * biasGradients{layer};
            weights{layer} = weights{layer} + weightVelocity{layer};
            biases{layer} = biases{layer} + biasVelocity{layer};
            assert(all(isfinite(weights{layer}), 'all') && all(isfinite(biases{layer}), 'all'), ...
                'A training update exceeded the double precision range.');
        end
    end
    lossHistory(epoch + 1) = objective(x, labels, weights, biases);
    accuracyHistory(epoch + 1) = mean((mlpInternal.forward(x, weights, biases) > 0) == labels);
end
end

function [loss, objective, weightGradients, biasGradients] = squaredErrorObjective(x, labels, weights, biases, lambda, scale)
%SQUAREDERROROBJECTIVE scale*mean((p-y).^2) + (lambda/2)*sum ||W||_F^2, p = sigmoid(t).
%   dJ/dt_i = (2*scale/B) * (p_i - y_i) * p_i * (1 - p_i).
if nargout > 2
    [logits, activations] = mlpInternal.forward(x, weights, biases);
else
    logits = mlpInternal.forward(x, weights, biases);
end
% p - y = (1 - 2y) * sigmoid(m) with m = (1 - 2y) t, computed without cancellation.
margin = (1 - 2 * labels) .* logits;
expNegativeAbs = exp(-abs(margin));
probabilityWrong = expNegativeAbs ./ (1 + expNegativeAbs);
positive = margin > 0;
probabilityWrong(positive) = 1 ./ (1 + expNegativeAbs(positive));
residual = (1 - 2 * labels) .* probabilityWrong;
loss = scale * mean(residual.^2);
penalty = 0;
for layer = 1:numel(weights)
    penalty = penalty + sum((sqrt(lambda) / sqrt(2) * weights{layer}).^2, 'all');
end
objective = loss + penalty;
assert(isfinite(objective), 'The training objective exceeded the double precision range.');
if nargout <= 2
    return
end
sigmoidSlope = expNegativeAbs ./ (1 + expNegativeAbs).^2;   % p(1-p), symmetric in t
delta = (2 * scale / size(x, 1)) * residual .* sigmoidSlope;
weightGradients = cell(size(weights));
biasGradients = cell(size(biases));
for layer = numel(weights):-1:1
    weightGradients{layer} = activations{layer}.' * delta + lambda * weights{layer};
    biasGradients{layer} = sum(delta, 1);
    if layer > 1
        delta = (delta * weights{layer}.') .* (1 - activations{layer}.^2);
    end
end
end

function errors = gradientChecks(lambda)
% Central differences on a small network with some saturated outputs.
stream = RandStream('mt19937ar', 'Seed', 7);
x = 2 * randn(stream, 12, 3);
labels = double(rand(stream, 12, 1) > 0.5);
labels(1:2) = [0; 1];
[weights, biases] = mlpInternal.initialize([3 5 1], stream);
weights = cellfun(@(W) 3 * W, weights, 'UniformOutput', false);
errors = struct( ...
    'BCE', gradientError(@(w, b) mlpInternal.batchObjective(x, labels, w, b, lambda), weights, biases), ...
    'MSE', gradientError(@(w, b) squaredErrorObjective(x, labels, w, b, lambda, 1), weights, biases), ...
    'HalfMSE', gradientError(@(w, b) squaredErrorObjective(x, labels, w, b, lambda, 0.5), weights, biases));
end

function worst = gradientError(objective, weights, biases)
[~, ~, weightGradients, biasGradients] = objective(weights, biases);
step = 1e-6;
worst = 0;
for layer = 1:numel(weights)
    for idx = 1:numel(weights{layer})
        plus = weights; plus{layer}(idx) = plus{layer}(idx) + step;
        minus = weights; minus{layer}(idx) = minus{layer}(idx) - step;
        [~, up] = objective(plus, biases);
        [~, down] = objective(minus, biases);
        worst = max(worst, relativeError((up - down) / (2 * step), weightGradients{layer}(idx)));
    end
    for idx = 1:numel(biases{layer})
        plus = biases; plus{layer}(idx) = plus{layer}(idx) + step;
        minus = biases; minus{layer}(idx) = minus{layer}(idx) - step;
        [~, up] = objective(weights, plus);
        [~, down] = objective(weights, minus);
        worst = max(worst, relativeError((up - down) / (2 * step), biasGradients{layer}(idx)));
    end
end
end

function value = relativeError(numeric, analytic)
value = abs(numeric - analytic) / max(1e-3, abs(numeric) + abs(analytic));
end

function result = summarize(rows, keys, extras)
% Equal-weight fold means and sample standard deviations (N - 1).
groups = unique(rows(:, keys), 'rows', 'stable');
result = table();
for g = 1:height(groups)
    match = true(height(rows), 1);
    for key = keys
        match = match & rows.(key) == groups.(key)(g);
    end
    part = rows(match, :);
    row = groups(g, :);
    row.NumFolds = height(part);
    row.MeanAccuracy = mean(part.Accuracy);
    row.StdAccuracy = std(part.Accuracy);
    row.MeanAUC = mean(part.AUC);
    row.StdAUC = std(part.AUC);
    row.TotalCorrect = sum(part.NumCorrect);
    for extra = extras
        row.("Mean" + extra) = mean(part.(extra));
    end
    result = [result; row]; %#ok<AGROW>
end
end

function out = gitOutput(root, gitArguments)
[status, out] = system(sprintf('git -C "%s" %s', root, gitArguments));
assert(status == 0, 'git %s failed: %s', gitArguments, out);
out = strip(string(out));
end
