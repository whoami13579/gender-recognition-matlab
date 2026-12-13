function model = fitModel(X, y, subjects, config, thresholdLogit)
%FITMODEL Fit scaling, Fisher LDA and the MLP on preprocessed training rows.
%   X is the output of optlda.preprocess for CONFIG.Preprocessing. Female
%   (1) is the positive class. THRESHOLDLOGIT (0, probability 0.5) is a
%   value chosen from training-only out-of-fold scores, never test data.
arguments
    X double
    y (:, 1) double
    subjects
    config (1, 1) struct
    thresholdLogit (1, 1) double = 0
end
started = tic;
rep = optlda.fitRepresentation(X, y, subjects, config);
mlp = optlda.trainMLP(rep.TrainingScores, y, subjects, config.MLP);
model = struct('SchemaVersion', 1, 'Method', "optimized-lda-mlp", 'Configuration', config, ...
    'Representation', rep, 'MLP', mlp, 'ThresholdLogit', thresholdLogit, ...
    'ThresholdProbability', 1 / (1 + exp(-thresholdLogit)), 'PositiveClass', 1, ...
    'NumTrainingSamples', numel(y), 'NumInputFeatures', size(X, 2), ...
    'Parameters', parameterSummary(rep, mlp, size(X, 2)), 'FitSeconds', toc(started));
end

function p = parameterSummary(rep, mlp, numFeatures)
p = struct('NumOriginalFeatures', numFeatures, 'NumFeatures', 1, ...
    'PreprocessingParameters', 0, 'FeatureNormalizationParameters', rep.Normalization.NumParameters, ...
    'ProjectionParameters', rep.LDA.NumFittedParameters, ...
    'MLPNormalizationParameters', mlp.NumNormalizationParameters, ...
    'ClassifierParameters', mlp.NumClassifierParameters, 'ThresholdParameters', 1);
p.CombinedParameterCount = p.FeatureNormalizationParameters + p.ProjectionParameters + ...
    p.MLPNormalizationParameters + p.ClassifierParameters + p.ThresholdParameters;
end
