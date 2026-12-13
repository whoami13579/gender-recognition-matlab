function rep = fitRepresentation(X, y, subjects, config)
%FITREPRESENTATION Fit feature scaling and Fisher LDA on training rows only.
%   REP.TrainingScores are the one-dimensional scores the MLP is trained on:
%   "in-sample" projects the training rows with the fitted LDA (as in the
%   original pipeline); "cross-fitted" scores each row with an LDA fitted
%   on the other subject-grouped training folds, so the MLP sees scores
%   distributed like those of unseen images. Only REP.Normalization and
%   REP.LDA are used at prediction time.
[normalization, Xn] = fitNormalization(X, config.FeatureNormalization);
lda = fitLDA(Xn, y, struct('Regularization', config.LDA.Regularization));
mode = string(config.FeatureFitting.Mode);
switch mode
    case "in-sample"
        scores = transformLDA(lda, Xn);
        foldOf = [];
    case "cross-fitted"
        [scores, foldOf] = crossFit(X, y, subjects, config);
    otherwise
        error('optlda:InvalidConfig', 'Unknown FeatureFitting mode "%s".', mode);
end
rep = struct('Normalization', normalization, 'LDA', lda, 'TrainingScores', scores, ...
    'CrossFitFolds', foldOf, 'FeatureFittingMode', mode, ...
    'NumParameters', normalization.NumParameters + lda.NumFittedParameters);
end

function [scores, foldOf] = crossFit(X, y, subjects, config)
options = config.FeatureFitting;
grouped = ~isempty(subjects);
if grouped
    folds = createFolds(y, subjects, struct('NumFolds', options.NumFolds, ...
        'RandomSeed', options.RandomSeed, 'GroupBySubject', true));
else
    folds = createFolds(y, [], struct('NumFolds', options.NumFolds, ...
        'RandomSeed', options.RandomSeed, 'GroupBySubject', false));
end
scores = NaN(numel(y), 1);
foldOf = zeros(numel(y), 1);
for k = 1:numel(folds)
    fit = folds(k).TrainIndices;
    held = folds(k).ValidationIndices;
    [normalization, Xn] = fitNormalization(X(fit, :), config.FeatureNormalization);
    lda = fitLDA(Xn, y(fit), struct('Regularization', config.LDA.Regularization));
    scores(held) = transformLDA(lda, applyNormalization(normalization, X(held, :)));
    foldOf(held) = k;
end
assert(all(isfinite(scores)), 'optlda:CrossFitIncomplete', 'Every training row must be cross-fitted once.');
end

function [normalization, Xn] = fitNormalization(X, mode)
mode = string(mode);
switch mode
    case "none"
        normalization = struct('Mode', mode, 'Mean', [], 'Scale', [], 'NumParameters', 0);
    case "pixel-zscore"
        mu = mean(X, 1);
        sigma = std(X, 0, 1);
        sigma(sigma <= 1e-8) = 1;
        normalization = struct('Mode', mode, 'Mean', mu, 'Scale', sigma, ...
            'NumParameters', 2 * size(X, 2));
    otherwise
        error('optlda:InvalidConfig', 'Unknown FeatureNormalization "%s".', mode);
end
Xn = applyNormalization(normalization, X);
end

function X = applyNormalization(normalization, X)
if normalization.Mode == "pixel-zscore"
    X = (X - normalization.Mean) ./ normalization.Scale;
end
end
