function [report, outer, final] = validateTraining(report, index, config)
profile = string(config.TrainingProfile);
report.TrainingProfile = profile;
report.Synthetic = profile == "synthetic";
report.MatchesExpectedProfile = false;
outer = [];
final = [];
try
    finalInternal.checkDatasetProfile(report, "training", false);
    report.MatchesExpectedProfile = true;
catch cause
    if profile == "official"
        rethrow(cause);
    end
    finalInternal.checkDatasetProfile(report, "training", true);
end
if profile ~= "general"
    return
end
assert(config.Partition.NumFolds == 5 && config.Partition.GroupBySubject && config.Search.NumFolds == 4 && ...
    config.Search.RandomSeed == 42 && config.Search.RecommendFinal, ...
    'genderRecognition:InvalidCVConfig','General requires grouped 5/4 CV and final selection with seed 42.');
assert(report.ConflictingLabelPairs == 0,'genderRecognition:ConflictingLabels', ...
    '%d identical decoded image pairs have conflicting labels.',report.ConflictingLabelPairs);
allRows = (1:report.NumImages).';
inner = struct('NumFolds',4,'GroupBySubject',true,'RandomSeed',42);
[folds, outer] = check(allRows,config.Partition,"outer CV");
for k = 1:5
    check(folds(k).TrainIndices,inner,"inner CV for outer fold " + k);
end
[~,final] = check(allRows,inner,"full-training selection");
    function [splits, assignment] = check(rows,settings,stage)
        y = index.Labels(rows);
        ids = index.Subjects(rows);
        counts = [numel(unique(ids(y==0))),numel(unique(ids(y==1)))];
        assert(all(counts >= settings.NumFolds),'genderRecognition:InsufficientClassGroups', ...
            '%s needs %d subjects per class. Male %d, Female %d.',stage,settings.NumFolds,counts(1),counts(2));
        [splits,part] = createFolds(y,ids,settings);
        assignment = part.SampleToFold(:);
        [~,first,group] = unique(index.Hashes(rows));
        assert(all(assignment == assignment(first(group))), 'genderRecognition:DuplicateLeakage', ...
            'Exact duplicate pixels cross folds in %s. Remove duplicate images.',stage);
    end
end
