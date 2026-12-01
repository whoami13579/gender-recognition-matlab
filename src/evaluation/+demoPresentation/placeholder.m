function placeholder(ax, message)
%PLACEHOLDER Annotate unavailable data without adding numerical marks.
cla(ax);
axis(ax, 'off');
text(ax, 0.5, 0.5, message, 'Units', 'normalized', 'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'middle', 'Interpreter', 'none', 'FontSize', 13);
end
