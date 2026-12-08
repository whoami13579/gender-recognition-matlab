function confusion(ax, matrices, methods, showNormalized)
%CONFUSION Draw count matrices, actual on rows and predicted on columns.
arguments
    ax
    matrices
    methods string = pipelineMethods()
    showNormalized (1,1) logical = false
end
s = demoPresentation.style(methods);
upper = max(1, max(matrices, [], 'all'));
for m = 1:numel(methods)
    values = matrices(:, :, m);
    imagesc(ax(m), values, [0 upper]);
    colormap(ax(m), [linspace(0.96,s.Colors(m,1),64).', ...
        linspace(0.97,s.Colors(m,2),64).', linspace(0.99,s.Colors(m,3),64).']);
    axis(ax(m), 'image');
    ax(m).YDir = 'reverse';
    ax(m).XTick = 1:2;
    ax(m).YTick = 1:2;
    ax(m).XTickLabel = s.Classes;
    ax(m).YTickLabel = s.Classes;
    if showNormalized
        ax(m).XTickLabel = ["Male", "Female"];
        ax(m).Toolbar.Visible = 'off';
    end
    title(ax(m), s.ShortNames(m));
    xlabel(ax(m), 'Predicted class');
    ylabel(ax(m), 'Actual class');
    for row = 1:2
        for col = 1:2
            color = [0.09 0.13 0.18];
            if values(row,col) / upper > 0.62
                color = [1 1 1];
            end
            count = string(values(row, col));
            label = count;
            if showNormalized
                proportion = "N/A";
                if sum(values(row, :)) > 0
                    proportion = compose("%.1f%%", 100 * values(row, col) / sum(values(row, :)));
                end
                label = [count; proportion];
            end
            text(ax(m), col, row, label, 'FontSize', 13, ...
                'Color', color, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
        end
    end
end
for m = numel(methods)+1:numel(ax)
    axis(ax(m), 'off');
end
end
