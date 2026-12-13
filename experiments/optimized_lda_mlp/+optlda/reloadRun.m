function run = reloadRun(runDirectory)
%RELOADRUN Load a saved run's results, frozen model and testing summaries.
folders = optlda.runFolders(runDirectory);
run = struct('RunDirectory', string(runDirectory), 'Results', [], 'Model', [], 'Frozen', [], 'Tests', {{}});
resultsPath = fullfile(folders.reports, "results.mat");
if isfile(resultsPath)
    loaded = load(resultsPath, 'results');
    run.Results = loaded.results;
end
modelPath = fullfile(folders.finalModel, "model.mat");
if isfile(modelPath)
    loaded = load(modelPath, 'model');
    run.Model = loaded.model;
    run.Frozen = jsondecode(fileread(fullfile(folders.finalModel, "frozen-configuration.json")));
end
tests = dir(fullfile(folders.testing, "*", "test-summary.json"));
run.Tests = arrayfun(@(t) jsondecode(fileread(fullfile(t.folder, t.name))), tests, 'UniformOutput', false);
end
