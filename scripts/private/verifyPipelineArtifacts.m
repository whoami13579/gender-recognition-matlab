function assignment = verifyPipelineArtifacts(m)
% Verify a saved chain from disk without fitting models or loading test images.
paths = string({m.Stages.Path});
for k = 1:8
    record = m.Stages(k);
    if k == 7 && strcmp(record.Status, 'Skipped') && paths(k) == "" && strlength(string(record.Digest)) == 0
        continue
    end
    assert(any(string(record.Status) == ["Completed","Reused"]) && paths(k) ~= "" && ...
        strcmp(pipelineArtifactDigest(paths(k)), record.Digest), 'genderRecognition:PipelineArtifact', ...
        'Missing or changed artifact at stage %d (%s).', k, paths(k));
end
report = jsondecode(fileread(paths(1)));
assert(strcmp(report.DecodedSHA256, m.Dataset.Digest) && report.NumImages == m.Dataset.SampleCount && ...
    strcmp(m.Dataset.Path, m.TrainingPath), 'genderRecognition:DemoArtifactMismatch', ...
    'Pipeline validation report belongs to different training data.');
saved = load(paths(2), 'assignment');
assignment = saved.assignment;
assignmentKey = finalInternal.checksum(assignment(:), false);
testDigest = "absent";
if paths(7) ~= ""
    audit = jsondecode(fileread(fullfile(paths(7), 'dataset-integrity.json')));
    testDigest = string(audit.DecodedSHA256);
end
extra = {"", "", "", assignmentKey, assignmentKey, string(m.TrainingPath), ...
    [string(m.TestingPath), testDigest], string(m.FoldROC)};
for k = 2:8
    assert(strcmp(m.Stages(k).Inputs, pipelineStageInputs(k, m, extra{k})), ...
        'genderRecognition:DemoArtifactMismatch', 'Pipeline stage %d has a different dependency chain.', k);
end
end
