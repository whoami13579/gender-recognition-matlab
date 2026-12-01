function data = projectionData(kind, model, preprocessor, scope, labels, coordinates)
%PROJECTIONDATA Select the fitted quantities needed for feature plots.
data = struct('Kind', kind, 'Scope', scope, 'Preprocessing', preprocessor.Options, ...
    'ImageSize', preprocessor.OutputImageSize, 'Options', model.Options, ...
    'NumSamples', model.NumTrainingSamples, 'Labels', labels(:), 'Coordinates', coordinates);
if kind == "pca"
    data.Eigenvalues = model.Eigenvalues;
    data.ExplainedVariance = model.ExplainedVarianceRatio;
    data.CumulativeVariance = model.CumulativeExplainedVariance;
    data.Retained = model.NumFeatures;
    data.Components = model.Components(:, 1:min(model.NumFeatures, 4));
else
    data.Means = model.ProjectedClassMeans;
    data.Separation = model.ProjectedMeanSeparation;
    data.Variances = [];
    if ~isempty(coordinates)
        data.Means = [mean(coordinates(labels == 0)), mean(coordinates(labels == 1))];
        data.Variances = [var(coordinates(labels == 0)), var(coordinates(labels == 1))];
    end
end
end
