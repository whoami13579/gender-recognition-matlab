function page = cvComplexityPage(run)
%CVCOMPLEXITYPAGE Summarize fitted outer-fold models from saved counts.
s = demoPresentation.style();
summary = run.Summary;
[known, order] = ismember(s.Methods, string(summary.Method));
names = ["Reduced feature dimensions", "Classifier parameters", "Combined parameters"];
fields = ["FoldFeatures", "FoldClassifierParameters", "FoldCombinedParameters"];
available = string(summary.Properties.VariableNames);
stats = nan(4, 3, numel(fields));
data = table(s.Names.', 'VariableNames', {'Method'});
for k = 1:numel(fields)
    stats(:,:,k) = foldRange(fields(k));
    data.(names(k)) = rangeText(stats(:,:,k));
end
for field = ["ProjectionParameters", "NormalizationParameters"]
    if ismember("Fold" + field, available)
        heading = replace(field, "Parameters", " parameters");
        data.(heading) = rangeText(foldRange("Fold" + field));
    end
end
[stage, source] = demoPresentation.cvProvenance(run);
note = ["Markers show fold medians. Whiskers span the minimum and maximum available outer-fold counts."; ...
    "Combined counts include projection, normalization and classifier parameters."];
page = demoPresentation.page("Model Complexity", [1 3], @draw, note, data);
page = demoPresentation.withProvenance(page, stage, source);

    function stats = foldRange(field)
        stats = nan(4, 3);
        if ~ismember(field, available)
            return
        end
        for m = find(known(:)).'
            values = summary.(field)(order(m), :);
            values = values(isfinite(values));
            if ~isempty(values)
                stats(m,:) = [min(values), median(values), max(values)];
            end
        end
    end

    function draw(ax)
        for k = 1:numel(ax)
            values = stats(:,:,k);
            present = isfinite(values(:,2));
            hold(ax(k), 'on');
            for m = find(present).'
                bounds = values(m,:);
                errorbar(ax(k), m, bounds(2), bounds(2)-bounds(1), bounds(3)-bounds(2), ...
                    'LineStyle', 'none', 'Marker', s.Markers(m), 'Color', s.Colors(m,:), ...
                    'MarkerFaceColor', s.Colors(m,:), 'LineWidth', 1.6, 'CapSize', 8, ...
                    'Tag', 'cv-fold-range');
            end
            set(ax(k), 'XTick', 1:4, 'XTickLabel', s.ShortNames, ...
                'XTickLabelRotation', 18, 'XLim', [0.5 4.5]);
            title(ax(k), names(k));
            ylabel(ax(k), 'Count');
            grid(ax(k), 'on');
            if any(present)
                limits = values(present,[1 3]);
                smallest = min(limits, [], 'all');
                largest = max(limits, [], 'all');
                if smallest > 0 && largest / smallest >= 20
                    ax(k).YScale = 'log';
                    ylim(ax(k), [smallest / 1.4, largest * 1.4]);
                    ylabel(ax(k), 'Count (log scale)');
                else
                    ylim(ax(k), [0, max(1, largest * 1.12)]);
                end
            end
            if any(~present)
                subtitle(ax(k), "Unavailable: " + strjoin(s.ShortNames(~present), ", "));
            end
        end
    end
end

function text = rangeText(bounds)
present = isfinite(bounds(:,2));
text = repmat("Unavailable", size(present));
text(present) = compose("%g [%g-%g]", bounds(present,2), bounds(present,1), bounds(present,3));
end
