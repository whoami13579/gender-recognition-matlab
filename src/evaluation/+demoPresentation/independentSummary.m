function summary = independentSummary(records)
%INDEPENDENTSUMMARY Prepare saved independent metrics and convert seconds to ms.
summary = table([records.Method].', 100*[records.Accuracy].', [records.AUC].', ...
    1000*arrayfun(@(r) medianSeconds(r.Timing.Inference.Classifier), records(:)), ...
    1000*arrayfun(@(r) medianSeconds(r.Timing.Inference.Pipeline), records(:)), ...
    'VariableNames', {'Method','AccuracyPct','AUC','ClassifierBatchMs','PipelineBatchMs'});
end

function value = medianSeconds(timing)
value = NaN;
if ~isempty(timing)
    value = timing.MedianSeconds;
end
end
