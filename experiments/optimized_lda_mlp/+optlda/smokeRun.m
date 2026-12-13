function out = smokeRun(keepOutputs, progress)
%SMOKERUN End-to-end check on synthetic data with the reduced budget.
%   Writes synthetic training and testing folders and a run under a fresh
%   temporary directory; removes everything unless KEEPOUTPUTS is true.
arguments
    keepOutputs (1, 1) logical = false
    progress = @(message) fprintf('%s\n', message)
end
root = string(tempname);
mkdir(root);
if ~keepOutputs
    cleanup = onCleanup(@() rmdir(root, 's'));
end
optlda.syntheticDataset(fullfile(root, "train"), 16, 11);
optlda.syntheticDataset(fullfile(root, "test"), 6, 99);
started = tic;
run = optlda.runOptimization(fullfile(root, "train"), fullfile(root, "results"), Budget="smoke", ...
    Ablations=["original", "threshold", "combined"], Progress=progress, Synthetic=true);
testDirectory = optlda.testFrozen(run, fullfile(root, "test"), EvaluationMode="general", Label="synthetic");
reloaded = optlda.reloadRun(run);
assert(~isempty(reloaded.Results) && ~isempty(reloaded.Model) && numel(reloaded.Tests) == 1, ...
    'optlda:SmokeFailed', 'The smoke run did not produce every artifact.');
out = struct('RunDirectory', run, 'TestDirectory', testDirectory, 'Seconds', toc(started), ...
    'NestedCombinedAccuracy', reloaded.Results.AblationSummary(end).MeanAccuracy, ...
    'TestAccuracy', reloaded.Tests{1}.Methods(1).Metrics.Accuracy, 'Kept', keepOutputs);
progress(sprintf('Smoke run passed in %.1f s (synthetic nested accuracy %.3f, synthetic test accuracy %.3f).', ...
    out.Seconds, out.NestedCombinedAccuracy, out.TestAccuracy));
end
