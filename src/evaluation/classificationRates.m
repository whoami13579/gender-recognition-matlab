function [precision, recall, f1] = classificationRates(matrix)
%CLASSIFICATIONRATES Positive-class rates with NaN for zero denominators.
tp = matrix(2, 2);
fp = matrix(1, 2);
fn = matrix(2, 1);
numerators = [tp, tp, 2*tp];
denominators = [tp+fp, tp+fn, 2*tp+fp+fn];
rates = numerators ./ denominators;
precision = rates(1);
recall = rates(2);
f1 = rates(3);
end
