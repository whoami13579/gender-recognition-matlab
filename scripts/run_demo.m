function demo = run_demo(action, options)
%RUN_DEMO Present saved project results and run explicitly requested operations.
%   SETUP; RUN_DEMO opens the menu. RUN_DEMO("quick", Name=Value) is batch safe.
%   See docs/en/demo-and-oral-presentation.md for actions and local paths.
arguments
    action (1,1) string {mustBeMember(action, ["menu", "quick", "results", ...
        "baseline", "train", "models", "image", "independent-status", ...
        "independent", "figures", "nested", "complete", "full"])} = "menu"
    options.PipelineRun (1,1) string = ""
    options.FullMode (1,1) string {mustBeMember(options.FullMode, ["reuse","resume","rebuild"])} = "reuse"
    options.TrainingPath (1,1) string = "train"
    options.TestingPath (1,1) string = "test"
    options.BaselineRun (1,1) string = ""
    options.NestedRun (1,1) string = ""
    options.CVMode (1,1) string {mustBeMember(options.CVMode, ["both", "baseline", "nested"])} = "both"
    options.FinalRun (1,1) string = ""
    options.IndependentAttempt (1,1) string = ""
    options.EvaluationMode (1,1) string {mustBeMember(options.EvaluationMode, ["official", "general", "retrospective"])} = "official"
    options.ForceEvaluation (1,1) logical = false
    options.OutputDirectory (1,1) string = "results/demo"
    options.ImagePath (1,1) string = ""
    options.ImageKind (1,1) string {mustBeMember(options.ImageKind, ["local", "training"])} = "local"
    options.ShowFigures (1,1) logical = any(action == ["menu","full"]) && usejava('awt') && usejava('desktop')
    options.Verbosity (1,1) string {mustBeMember(options.Verbosity, ["", "summary", "detailed", "debug"])} = ""
    options.FoldDetails (1,1) logical = false
    options.FoldROC (1,1) logical = false
    options.Synthetic (1,1) logical
    options.TrainingProfile (1,1) string = ""
    options.DiscoverDefaultRuns (1,1) logical = true
    options.MenuInput (1,1) function_handle = @readDemoInput
    options.ImagePicker (1,1) function_handle = @pickDemoImage
    options.CancelRequested (1,1) function_handle = @() false
    options.SyntheticCVOverrides (1,1) struct = struct()
end
discoverProfiles = options.TrainingProfile == "" && ...
    (~isfield(options, 'Synthetic') || ~options.Synthetic);
options = finalInternal.trainingOptions(options);
if options.Verbosity == ""
    options.Verbosity = defaultVerbosity(action);
elseif options.Verbosity ~= "summary"
    options.FoldDetails = true;
end
if options.ShowFigures && ~usejava('awt')
    fprintf('Graphical display unavailable. Using Command Window summaries or file export.\n');
    options.ShowFigures = false;
end
assert(options.Synthetic || isempty(fieldnames(options.SyntheticCVOverrides)), ...
    'genderRecognition:DemoDataScope', 'CV fixture overrides require Synthetic=true.');
if action == "full"
    demo = demoFullPipeline(options, @execute);
elseif action == "menu"
    demo = demoMenu(options, @execute);
elseif action == "complete"
    demo = demoMenu(options, @execute, "complete", discoverProfiles);
else
    [options.TrainingPath, options.TestingPath] = ...
        finalInternal.resolveTrainingPath(options.TrainingPath, options.TestingPath);
    demo = execute(action, options);
end
end

function mode = defaultVerbosity(action)
mode = "detailed";
if action == "menu"
    mode = "summary";
end
end

function value = readDemoInput(prompt)
value = input(prompt, 's');
end

function demo = execute(action, options, progress)
if nargin < 3
    progress = @showProgress;
end
demo = struct();
switch action
    case {"quick", "results"}
        demo.Baseline = demoCV("baseline", options);
        demo.Nested = demoCV("nested", options);
        final = [];
        if action == "quick"
            [final, pipelines] = demoModels(options);
        end
        verifyDemoArtifacts(demo.Baseline, demo.Nested, final, [], options.Verbosity ~= "summary");
        if options.CVMode ~= "nested"
            showDemoCV(demo.Baseline, "baseline", options.FoldDetails, options.Verbosity);
        end
        if options.CVMode ~= "baseline"
            showDemoCV(demo.Nested, "nested", options.FoldDetails, options.Verbosity);
            if options.FoldDetails && options.Verbosity ~= "summary" && demo.Nested.OutputDirectory ~= ""
                demoSearchPages(demo.Nested, options.Verbosity, true);
            end
        end
        if action == "quick"
            demo.Final = final;
            showDemoModels(demo.Final, pipelines, true, options.Verbosity);
            if strlength(options.ImagePath) > 0
                demo.Prediction = demoImage(pipelines, options);
            end
            fprintf('Independent testing is a separate action (independent-status or independent).\n');
        end
    case {"baseline", "nested"}
        destination = fullfile(finalInternal.resolvePath(options.OutputDirectory), "cross-validation");
        overrides = options.SyntheticCVOverrides;
        overrides.TrainingProfile = options.TrainingProfile;
        overrides.Mode = action;
        overrides.OutputDirectory = destination;
        overrides.GeneratePlots = false;
        overrides.ExportResults = true;
        field = "Baseline";
        if action == "nested"
            field = "Nested";
        end
        demo.(field) = run_cross_validation(options.TrainingPath, overrides, progress);
        fprintf('Use %sRun to display this saved training-side run.\n', field);
    case "train"
        options.CVMode = "both";
        baseline = demoCV("baseline", options);
        nested = demoCV("nested", options);
        destination = fullfile(finalInternal.resolvePath(options.OutputDirectory), "final-evaluation");
        demo.Final = run_final_training(options.TrainingPath, OutputDirectory=destination, ...
            BaselineRun=baseline.OutputDirectory, NestedRun=nested.OutputDirectory, ...
            TrainingProfile=options.TrainingProfile, Progress=@showProgress);
        if options.ShowFigures
            current = options;
            current.FinalRun = demo.Final.OutputDirectory;
            [info, pipelines] = demoModels(current);
            showDemoPages("Final models", demoPresentation.modelPages(info, pipelines), options);
        end
    case "models"
        [demo.Final, pipelines] = demoModels(options);
        showDemoModels(demo.Final, pipelines, true, options.Verbosity);
        showDemoPages("Verified final models", demoPresentation.modelPages(demo.Final, pipelines), options);
    case "image"
        [demo.Final, pipelines] = demoModels(options);
        showDemoModels(demo.Final, pipelines, false, options.Verbosity);
        demo.Prediction = demoImage(pipelines, options);
    case {"independent-status", "independent"}
        [demo.Final, pipelines] = demoModels(options);
        showDemoModels(demo.Final, pipelines, false, options.Verbosity);
        demo.Independent = demoIndependent(demo.Final, options, action == "independent");
        if action == "independent" && options.ShowFigures && demo.Independent.Status == "complete"
            demoPresentation.showTestingDashboard(demo.Independent.OutputDirectory, options.OutputDirectory);
        else
            showDemoPages(demo.Independent.Context, demoPresentation.evaluationPages(demo.Independent, "independent"), options);
        end
    case "figures"
        demo.FigureDirectory = demoFigures(options);
end
end

function showProgress(message)
fprintf('%s\n', message);
end
