function demo = pipelinePresent(m, options, training, assignment, selectTesting)
if nargin < 4
    assignment = verifyPipelineArtifacts(m);
end
paths = string({m.Stages.Path});
options.BaselineRun = paths(4);
options.NestedRun = paths(5);
options.FinalRun = paths(6);
options.DiagnosticDirectory = paths(3); % Exact projection diagnostics for this run.
options.CVMode = "both";
assert(strcmp(m.Dataset.Digest, training.Digest) && m.Dataset.SampleCount == training.SampleCount && ...
    finalInternal.recordedProfile(m.Dataset) == finalInternal.recordedProfile(training), ...
    'genderRecognition:DemoArtifactMismatch', 'Pipeline validation report belongs to different training data.');
baseline = pipelineCheckCV("baseline", paths(4), options, training, assignment);
nested = pipelineCheckCV("nested", paths(5), options, training, assignment);
[model.Info, model.Pipelines] = pipelineCheckFinal(paths(6), options, baseline, nested, training);
if paths(7) ~= ""
    meta = demoTestAttempt(paths(7), model.Info);
    assert(string(meta.Status) == "complete" && string(meta.EvaluationMode) == "official" && ...
        string(meta.TestingPath) == string(m.TestingPath), 'genderRecognition:DemoIndependentMismatch', ...
        'The pipeline references another evaluation mode or testing dataset.');
end
recordedStatus = string(m.Stages(7).Status);
if nargin < 5
    options.IndependentAttempt = paths(7);
    options.EvaluationMode = "official";
    independent = demoIndependent(model.Info, options, false, false);
else
    entry = struct('Path', paths(6), 'Value', model);
    independent = selectTesting(entry, paths(7));
end
environment = struct('Training', "Verified", 'Testing', recordedStatus);
if independent.Status == "complete" && independent.OutputDirectory ~= paths(7)
    environment.TestingNote = "Recorded pipeline Stage 7: " + recordedStatus + ...
        ". Displaying a separate saved evaluation. The original figure exports belong to the recorded run.";
    fprintf('%s\n', environment.TestingNote);
end
demo = demoComplete(baseline, nested, model, options, @() options.ImagePath, ...
    @() independent, false, environment);
demo.FigureDirectory = paths(8);
demo.PipelineDirectory = string(m.RunDirectory);
demo.PipelineTesting = struct('Status', recordedStatus, 'OutputDirectory', paths(7));
end
