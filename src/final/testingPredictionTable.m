function rows = testingPredictionTable(predictions, filenames, method, filter)
%TESTINGPREDICTIONTABLE Show raw scores and per-method correctness by sample.
arguments
    predictions struct
    filenames (:,1) string
    method (1,1) string = ""
    filter (1,1) string {mustBeMember(filter, ["all", "correct", "incorrect", "disagree"])} = "all"
end
labels = predictions(1).Labels(:);
values = reshape([predictions.Predictions], numel(labels), []);
correct = values == labels;
disagree = any(values ~= values(:, 1), 2);
methods = string({predictions.Method});
active = method == "" | methods == method;
assert(any(active), 'genderRecognition:UnknownTestingMethod', 'This attempt did not evaluate %s.', method);
keep = true(size(labels));
switch filter
    case "correct"
        keep = all(correct(:, active), 2);
    case "incorrect"
        keep = any(~correct(:, active), 2);
    case "disagree"
        keep = disagree;
end
rows = table(find(keep), filenames(keep), labels(keep), disagree(keep), ...
    'VariableNames', {'Sample', 'Filename', 'Ground truth', 'Methods disagree'});
for k = find(active)
    stem = methods(k);
    rows.(stem + " prediction") = values(keep, k);
    rows.(stem + " score") = predictions(k).Scores(keep);
    rows.(stem + " correct") = correct(keep, k);
end
end
