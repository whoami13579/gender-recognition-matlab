function r = reproduceOriginal(images, store, y, subjects, spec)
%REPRODUCEORIGINAL Stage A: compare the wrapper with the project pipeline.
%   For each outer fold, fit the project's fitPipeline("lda-mlp") with its
%   default configuration and this pipeline's original configuration on
%   the same rows, then compare validation logits and labels.
outer = createFolds(y, subjects, spec.OuterPartition);
config = spec.Original;
differences = zeros(numel(outer), 1);
sameLabels = false(numel(outer), 1);
projectLogits = NaN(numel(y), 1);
wrapperLogits = NaN(numel(y), 1);
for f = 1:numel(outer)
    rows = outer(f).TrainIndices;
    held = outer(f).ValidationIndices;
    pipeline = fitPipeline(images(rows), y(rows), "lda-mlp", defaultPipelineConfig());
    [projectLabels, projectScores] = predictPipeline(pipeline, images(held));
    fold = optlda.fitAndScore(store, y, subjects, rows, held, config, 0);
    differences(f) = max(abs(projectScores - fold.Logits));
    sameLabels(f) = isequal(projectLabels, fold.Predictions);
    projectLogits(held) = projectScores;
    wrapperLogits(held) = fold.Logits;
end
r = struct('FoldMaxAbsLogitDifference', differences, 'MaxAbsLogitDifference', max(differences), ...
    'IdenticalLabels', all(sameLabels), 'Identical', all(differences == 0) && all(sameLabels), ...
    'ProjectMetrics', optlda.metrics(y, double(projectLogits > 0), projectLogits), ...
    'WrapperMetrics', optlda.metrics(y, double(wrapperLogits > 0), wrapperLogits));
end
