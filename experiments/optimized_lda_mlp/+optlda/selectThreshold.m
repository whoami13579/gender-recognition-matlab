function [thresholdLogit, criterion] = selectThreshold(y, logits, rule)
%SELECTTHRESHOLD Deterministic decision threshold from training-only scores.
%   Predict female when logit > threshold. RULE is "default" (logit 0,
%   probability 0.5), "accuracy", "balanced-accuracy" or "youden".
%   Candidates are 0 and the midpoints between consecutive distinct scores
%   (plus one value below and above all scores). Ties prefer the candidate
%   closest to 0 (probability 0.5), then the lower one. Youden's J equals
%   2 * balanced accuracy - 1, so both select the same threshold.
rule = string(rule);
if rule == "default"
    thresholdLogit = 0;
    criterion = score(y, logits > 0, "accuracy");
    return
end
if ~ismember(rule, ["accuracy", "balanced-accuracy", "youden"])
    error('optlda:InvalidConfig', 'Unknown threshold rule "%s".', rule);
end
values = unique(logits(:));
candidates = [values(1) - 1; (values(1:end-1) + values(2:end)) / 2; values(end) + 1; 0];
candidates = unique(candidates);
criteria = arrayfun(@(t) score(y, logits > t, rule), candidates);
best = max(criteria);
tied = candidates(abs(criteria - best) <= 1e-12);
distance = abs(tied);
tied = tied(abs(distance - min(distance)) <= 1e-12);
thresholdLogit = min(tied);
criterion = best;
end

function value = score(y, predicted, rule)
predicted = double(predicted);
switch rule
    case "accuracy"
        value = mean(predicted == y);
    otherwise
        tpr = mean(predicted(y == 1) == 1);
        tnr = mean(predicted(y == 0) == 0);
        value = (tpr + tnr) / 2;
        if rule == "youden"
            value = tpr + tnr - 1;
        end
end
end
