function exportPage(page, directory, name)
%EXPORTPAGE Render one chart to both supported report formats.
assert(~isempty(page.Draw), 'genderRecognition:DemoNoChart', 'Select a chart to export.');
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1240 720]);
cleanup = onCleanup(@() delete(fig));
layout = tiledlayout(fig, page.Shape(1), page.Shape(2), 'TileSpacing', 'compact');
for k = 1:prod(page.Shape)
    ax(k) = nexttile(layout); %#ok<AGROW>
    ax(k).FontSize = 12;
end
page.Draw(ax);
title(layout, page.Name, 'FontSize', 17);
if isscalar(page.Note) && page.Note ~= ""
    subtitle(layout, page.Note, 'Interpreter', 'none');
end
exportgraphics(layout, fullfile(directory, name + ".png"), 'Resolution', 180, 'BackgroundColor', 'white');
exportgraphics(layout, fullfile(directory, name + ".pdf"), 'ContentType', 'vector', 'BackgroundColor', 'white');
end
