function [selected, order] = rankCandidates(table)
%RANKCANDIDATES Apply the pre-registered selection rule to candidate rows.
%   Most correct, lowest fold-accuracy SD, highest mean AUC, fewest
%   classifier parameters, earliest candidate (tolerance 1e-12).
tolerance = 1e-12;
eligible = find([table.Valid]);
selected = [];
order = [];
if isempty(eligible)
    return
end
keys = [-[table(eligible).Correct]; [table(eligible).StdAccuracy]; -[table(eligible).MeanAUC]; ...
    [table(eligible).ClassifierParameters]; eligible].';
% Quantize continuous keys so values within tolerance compare as equal.
keys(:, 2:3) = round(keys(:, 2:3) / tolerance) * tolerance;
[~, idx] = sortrows(keys);
order = eligible(idx);
selected = order(1);
end
