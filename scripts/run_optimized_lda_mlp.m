function out = run_optimized_lda_mlp(action, options)
%RUN_OPTIMIZED_LDA_MLP Experimental fifth method: optimized LDA + MLP (Issue #50).
%   Independent of the four project pipelines, which it never modifies.
%   Relative paths resolve from the repository root. Outputs go to a new
%   local run directory under results/optimized-lda-mlp (Git-ignored).
%
%   setup;
%   run_optimized_lda_mlp("smoke");                      % synthetic end-to-end check
%   run = run_optimized_lda_mlp("optimize");             % search, nested CV, freeze
%   run_optimized_lda_mlp("test", RunDirectory=run, TestingPath="test1", ...
%       EvaluationMode="general", ReferenceRun="results/final-evaluation/run-...");
%   run_optimized_lda_mlp("compare", RunDirectory=run, ReferenceRoot="results/...");
%   run_optimized_lda_mlp("figures", RunDirectory=run);  % regenerate figures/reports
%   r = run_optimized_lda_mlp("reload", RunDirectory=run);
%   run_optimized_lda_mlp("audit", DatasetPaths=["train" "test1"]);
%
%   Actions: smoke | optimize | test | compare | figures | reload | audit.
%   Testing requires a frozen model and never influences selection.
arguments
    action (1, 1) string {mustBeMember(action, ["smoke", "optimize", "test", "compare", "figures", "reload", "audit"])} = "optimize"
    options.TrainingPath (1, 1) string = "train"
    options.OutputRoot (1, 1) string = "results/optimized-lda-mlp"
    options.RunDirectory (1, 1) string = ""
    options.Budget (1, 1) string {mustBeMember(options.Budget, ["full", "smoke"])} = "full"
    options.Ablations (1, :) string = strings(1, 0)
    options.TestingPath (1, 1) string = ""
    options.EvaluationMode (1, 1) string {mustBeMember(options.EvaluationMode, ["general", "retrospective", "official"])} = "general"
    options.Label (1, 1) string = ""
    options.ReferenceRun (1, 1) string = ""
    options.ReferenceRoot (1, 1) string = ""
    options.DatasetPaths (1, :) string = strings(1, 0)
    options.KeepOutputs (1, 1) logical = false
    options.ShowFigures (1, 1) logical = false
    options.Progress = @(message) fprintf('%s\n', message)
end
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'experiments', 'optimized_lda_mlp'));
resolve = @(path) resolvePath(root, path);
switch action
    case "smoke"
        out = optlda.smokeRun(options.KeepOutputs, options.Progress);
    case "optimize"
        out = optlda.runOptimization(resolve(options.TrainingPath), resolve(options.OutputRoot), ...
            Budget=options.Budget, Ablations=options.Ablations, RunDirectory=resolve(options.RunDirectory), ...
            Progress=options.Progress, ShowFigures=options.ShowFigures);
    case "test"
        requireRun(options.RunDirectory);
        assert(strlength(options.TestingPath) > 0, 'optlda:MissingTestingPath', 'Specify TestingPath.');
        out = optlda.testFrozen(resolve(options.RunDirectory), resolve(options.TestingPath), ...
            EvaluationMode=options.EvaluationMode, Label=options.Label, ...
            ReferenceRun=resolve(options.ReferenceRun), TrainingPath=resolve(options.TrainingPath), ...
            ShowFigures=options.ShowFigures);
        options.Progress("Saved testing results to " + out);
    case "compare"
        requireRun(options.RunDirectory);
        out = optlda.compareMethods(resolve(options.RunDirectory), resolve(options.ReferenceRoot), ...
            ShowFigures=options.ShowFigures);
    case "figures"
        requireRun(options.RunDirectory);
        optlda.writeReports(resolve(options.RunDirectory));
        out = optlda.makeFigures(resolve(options.RunDirectory), ShowFigures=options.ShowFigures);
    case "reload"
        requireRun(options.RunDirectory);
        out = optlda.reloadRun(resolve(options.RunDirectory));
    case "audit"
        paths = arrayfun(resolve, options.DatasetPaths);
        [~, names] = arrayfun(@fileparts, paths);
        out = optlda.auditDatasets(paths, names);
end
end

function path = resolvePath(root, path)
path = string(path);
if strlength(path) == 0 || startsWith(path, ["/", "\"]) || ~isempty(regexp(path, '^[A-Za-z]:', 'once'))
    return
end
path = fullfile(root, path);
end

function requireRun(runDirectory)
assert(strlength(runDirectory) > 0, 'optlda:MissingRunDirectory', 'Specify RunDirectory.');
end
