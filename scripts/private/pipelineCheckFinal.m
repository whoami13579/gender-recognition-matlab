function [info, pipelines] = pipelineCheckFinal(path, options, baseline, nested, identity)
options.FinalRun = path;
[info, pipelines] = demoModels(options);
verifyDemoArtifacts(baseline, nested, info, identity, false);
assert(info.Selection == "verified-issue-11-full-training-selection" && ...
    strcmp(info.TrainingPath, options.TrainingPath) && isfield(info.Comparison, 'OuterAssignment'), ...
    'genderRecognition:DemoArtifactMismatch', 'Missing full-training handoff in %s.', path);
for mode = ["Baseline","Nested"]
    cv = baseline;
    if mode == "Nested"
        cv = nested;
    end
    saved = info.Comparison.(mode);
    assert(saved.NumFolds == numel(cv.Folds) && strcmp(saved.SourceRevision, cv.Metadata.RepositoryCommit), ...
        'genderRecognition:DemoArtifactMismatch', 'Different %s CV source in %s.', mode, path);
    for field = ["MeanAccuracy","StdAccuracy","MeanAUC","StdAUC"]
        a = saved.(field)(:);
        b = cv.Summary.(field)(:);
        assert(isequal(size(a), size(b)) && all(abs(a - b) <= 8 * eps(max(abs(a), abs(b)))), ...
            'genderRecognition:DemoArtifactMismatch', 'Different %s CV measurements in %s.', mode, path);
    end
end
end
