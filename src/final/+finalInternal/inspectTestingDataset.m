function [report, images, samples, hashes] = inspectTestingDataset(path, training, trainingIndex, synthetic)
%INSPECTTESTINGDATASET Audit test data only after its frozen bundle is verified.
path = finalInternal.resolvePath(path);
trainingPath = finalInternal.resolvePath(string(training.TrainingPath));
report = struct('TestingPath', path, 'Status', "blocked", 'Reason', "", 'ErrorID', "", ...
    'NumImages', 0, 'ClassCounts', [0 0], 'OfficialEligible', false, ...
    'OfficialEligibilityReason', "Dataset integrity must pass first.", 'OverlapStatus', "Not checked", ...
    'InvalidEntries', strings(0, 1));
images = {};
samples = table();
hashes = strings(0, 1);
if training.MaterialIntegrityDefect
    report.Reason = "Material training integrity defect affecting the Issue #11 evidence.";
    return
end
if path == trainingPath || (ispc && strcmpi(path, trainingPath))
    report.Reason = "The canonical training and testing directories are identical.";
    return
end
if ~isfolder(path) && ~isfile(path)
    report.Status = "unavailable";
    report.Reason = "The configured evaluation directory is absent.";
    return
end
try
    [images, index, integrity, samples, issues] = finalInternal.loadImages(path);
catch cause
    report.Status = "incomplete";
    report.Reason = string(cause.message);
    report.ErrorID = string(cause.identifier);
    return
end
hashes = index.Hashes;
fields = string(fieldnames(integrity)).';
for field = fields
    report.(field) = integrity.(field);
end
report.ImageFormats = "PNG";
report.InvalidEntries = [issues.Message];
report.NumInvalidEntries = numel(issues);
report.NumValidImages = report.NumImages;
report.NumImages = report.NumImages + nnz([issues.Image]);
if ~isempty(issues)
    report.Status = "incomplete";
    report.DecodedSHA256 = "";
    report.Reason = strjoin(report.InvalidEntries, newline);
    report.ErrorID = issues(1).Identifier;
    return
end
report = finalInternal.testOverlap(report, trainingIndex, index);
report.OverlapStatus = "No exact decoded-pixel matches with training";
if report.TrainingTestDuplicatePairs > 0
    report.OverlapStatus = "Exact decoded-pixel overlap with training";
end
if report.TrainingTestDuplicatePairs > 0 || report.ConflictingLabelPairs > 0
    report.Reason = "Exact decoded-pixel overlap or conflicting labels invalidate this test set.";
    return
end
report.Status = "passed";
try
    finalInternal.checkDatasetProfile(report, "testing", synthetic);
    assert(~isfield(training,'TrainingProfile') || ~strcmp(training.TrainingProfile,'general'), ...
        'genderRecognition:UnexpectedDatasetProfile','General-trained models cannot claim Official testing.');
    report.OfficialEligible = ~synthetic;
    report.OfficialEligibilityReason = "Meets the course testing profile and recorded integrity checks.";
    if synthetic
        report.OfficialEligibilityReason = "The frozen bundle is synthetic.";
    end
catch cause
    report.OfficialEligibilityReason = string(cause.message);
end
end
