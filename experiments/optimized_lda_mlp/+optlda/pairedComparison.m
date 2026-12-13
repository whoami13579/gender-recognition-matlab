function c = pairedComparison(y, predA, predB, scoreA, scoreB, subjects, spec)
%PAIREDCOMPARISON Compare model B against reference A on the same samples.
%   Reports the accuracy difference (B - A), discordant counts and an exact
%   two-sided McNemar test (independence of images assumed), plus subject-
%   cluster bootstrap percentile intervals for the accuracy and AUC
%   differences, which respect repeated images of the same subject.
correctA = predA == y;
correctB = predB == y;
onlyA = nnz(correctA & ~correctB);
onlyB = nnz(~correctA & correctB);
discordant = onlyA + onlyB;
if discordant == 0
    pValue = 1;
else
    k = 0:min(onlyA, onlyB);
    pValue = min(1, 2 * sum(exp(gammaln(discordant + 1) - gammaln(k + 1) - gammaln(discordant - k + 1) - discordant * log(2))));
end
[~, aucA] = computeROC(y, scoreA);
[~, aucB] = computeROC(y, scoreB);
c = struct('NumSamples', numel(y), 'CorrectA', nnz(correctA), 'CorrectB', nnz(correctB), ...
    'AccuracyDifference', mean(correctB) - mean(correctA), ...
    'AdditionalCorrect', nnz(correctB) - nnz(correctA), 'OnlyACorrect', onlyA, 'OnlyBCorrect', onlyB, ...
    'McNemarExactP', pValue, 'AUCA', aucA, 'AUCB', aucB, 'AUCDifference', aucB - aucA, ...
    'MaleErrorRateA', mean(~correctA(y == 0)), 'MaleErrorRateB', mean(~correctB(y == 0)), ...
    'FemaleErrorRateA', mean(~correctA(y == 1)), 'FemaleErrorRateB', mean(~correctB(y == 1)), ...
    'BootstrapReplicates', 0, 'AccuracyDifferenceCI', [NaN NaN], 'AUCDifferenceCI', [NaN NaN], ...
    'BootstrapUnit', "subject");
[groups, ~, index] = unique(subjects);
G = numel(groups);
if G < 2 || all(y == y(1))
    return
end
B = spec.Statistics.BootstrapReplicates;
stream = RandStream('mt19937ar', 'Seed', spec.Statistics.BootstrapSeed);
members = accumarray(index, (1:numel(y)).', [], @(v) {v});
accDiff = NaN(B, 1);
aucDiff = NaN(B, 1);
for b = 1:B
    draw = vertcat(members{randi(stream, G, G, 1)});
    yb = y(draw);
    accDiff(b) = mean(correctB(draw)) - mean(correctA(draw));
    if any(yb == 0) && any(yb == 1)
        [~, a] = computeROC(yb, scoreA(draw));
        [~, bb] = computeROC(yb, scoreB(draw));
        aucDiff(b) = bb - a;
    end
end
alpha = (1 - spec.Statistics.Confidence) / 2;
c.BootstrapReplicates = B;
c.AccuracyDifferenceCI = percentile(accDiff, [alpha 1 - alpha]);
c.AUCDifferenceCI = percentile(aucDiff(isfinite(aucDiff)), [alpha 1 - alpha]);
end

function q = percentile(values, probabilities)
% Linear interpolation between order statistics (type 7), base MATLAB only.
values = sort(values(:));
n = numel(values);
q = NaN(size(probabilities));
if n == 0
    return
end
position = 1 + (n - 1) * probabilities;
lower = floor(position);
upper = min(lower + 1, n);
q = values(lower).' + (position - lower) .* (values(upper).' - values(lower).');
end
