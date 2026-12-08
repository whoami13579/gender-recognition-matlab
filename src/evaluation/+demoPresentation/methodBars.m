function methodBars(ax, values, label, limits, groups, deviations, methods)
%METHODBARS Method-colored bars with optional groups and fold variation.
arguments
    ax
    values double
    label (1,1) string
    limits (1,:) double = []
    groups string = strings(1, 0)
    deviations double = []
    methods string = pipelineMethods()
end
s = demoPresentation.style(methods);
if ~any(isfinite(values), 'all')
    demoPresentation.placeholder(ax, label + " unavailable");
    return
end
count = numel(methods);
colors = s.Colors;
if count == 1 && size(values, 2) > 1
    % BAR treats a row vector as a single series. The second row lies outside the axes.
    values(2, :) = NaN;
    colors(2, :) = colors(1, :);
end
bars = bar(ax, values, 'FaceColor', 'flat');
hold(ax, 'on');
for k = 1:numel(bars)
    bars(k).CData = colors;
    bars(k).EdgeColor = [0.16 0.23 0.30];
    if k > 1
        bars(k).FaceAlpha = 0.35;
        bars(k).LineStyle = '--';
    end
    if ~isempty(deviations) && any(isfinite(deviations(:, k)))
        errorbar(ax, bars(k).XEndPoints, values(:, k), min(deviations(:, k), values(:, k)), deviations(:, k), ...
            'k.', 'HandleVisibility', 'off');
    end
end
if ~isempty(groups)
    legend(ax, bars, groups, 'Location', 'northoutside', 'Orientation', 'horizontal');
end
ax.XTick = 1:count;
ax.XTickLabel = s.ShortNames;
ax.XTickLabelRotation = 15;
ax.XLim = [0.45 count+0.55];
if ~isempty(limits)
    ylim(ax, limits);
else
    ax.YLim(1) = 0;
end
title(ax, label);
grid(ax, 'on');
if any(~isfinite(values), 'all')
    subtitle(ax, 'Blank values are unavailable');
end
end
