function report = testOverlap(report, training, testing)
[hashes, ~, groups] = unique(training.Hashes(:));
counts = accumarray([groups, training.Labels(:) + 1], 1, [numel(hashes), 2]);
[matched, rows] = ismember(testing.Hashes(:), hashes);
report.TrainingTestDuplicatePairs = sum(counts(rows(matched), :), 'all');
report.TestImagesWithTrainingMatch = nnz(matched);
oppositeClass = 2 - testing.Labels(matched);
report.TrainingTestConflictingLabelPairs = sum(counts(sub2ind(size(counts), rows(matched), oppositeClass)));
report.SharedClassQualifiedSubjectIDs = numel(intersect(training.Subjects, testing.Subjects));
report.SharedNumericSubjectIDs = numel(intersect( ...
    extractAfter(string(training.Subjects), "_"), extractAfter(string(testing.Subjects), "_")));
end
