function showPages(parent, pages, outputDirectory, useSelector)
%SHOWPAGES Browse and render related charts or tables in one container.
arguments
    parent
    pages
    outputDirectory
    useSelector (1,1) logical = true
end
if ~useSelector && isempty(pages.Draw)
    renderPage(parent, pages);
    return
end
grid = uigridlayout(parent, [2 2], 'ColumnWidth', {'1x', 190}, ...
    'RowHeight', {34, '1x'}, 'BackgroundColor', [1 1 1]);
if useSelector
    selector = uidropdown(grid, 'Items', [pages.Name], 'FontSize', 14, 'Tag', 'demo-page-selector');
    selector.ValueChangedFcn = @(~, ~) render();
end
button = uibutton(grid, 'Text', 'Export PNG and PDF', 'FontSize', 13, 'Tag', 'demo-page-export');
button.Layout.Column = 2;
body = uipanel(grid, 'BorderType', 'none', 'BackgroundColor', [1 1 1]);
body.Layout.Row = 2;
body.Layout.Column = [1 2];
button.ButtonPushedFcn = @(~, ~) exportSelected();
render();

    function page = currentPage()
        page = pages;
        if useSelector
            page = pages([pages.Name] == string(selector.Value));
        end
    end

    function render()
        page = currentPage();
        delete(body.Children);
        button.Enable = onOff(~isempty(page.Draw));
        renderPage(body, page);
    end

    function exportSelected()
        page = currentPage();
        try
            writeLock = finalInternal.artifactWriteLock(); %#ok<NASGU>
            [directory, staging] = finalInternal.newRun(outputDirectory, "figures-");
            name = demoPresentation.figureName(page.Name);
            demoPresentation.exportPage(page, staging, name);
            finalInternal.moveArtifact(staging, directory);
            fprintf('Local figures: %s\n', directory);
            uialert(ancestor(body, 'figure'), directory, 'Figures exported', 'Icon', 'success');
        catch cause
            uialert(ancestor(body, 'figure'), cause.message, 'Export failed');
        end
    end
end

function renderPage(parent, page)
heights = {};
hasNote = any(strlength(page.Note) > 0);
hasChart = ~isempty(page.Draw);
hasTable = ~isempty(page.Table);
if hasNote
    heights{end+1} = min(180, max(44, 22 * numel(page.Note) + 15));
end
if hasChart
    heights{end+1} = '1x';
end
if hasTable && hasChart
    heights{end+1} = min(168, 28 * (height(page.Table) + 1));
elseif hasTable || ~hasChart
    heights{end+1} = '1x';
end
pane = uigridlayout(parent, [numel(heights) 1], 'BackgroundColor', [1 1 1], ...
    'RowHeight', heights);
if hasNote
    note = uitextarea(pane, 'Value', cellstr(page.Note(:)), 'Editable', 'off', ...
        'FontSize', 13, 'FontColor', [0.18 0.27 0.37], 'BackgroundColor', [0.96 0.98 1]);
    note.Layout.Row = 1;
end
if hasChart
    charts = uigridlayout(pane, page.Shape, 'Padding', [4 4 4 4], ...
        'BackgroundColor', [1 1 1], 'RowHeight', repmat({'1x'}, 1, page.Shape(1)), ...
        'ColumnWidth', repmat({'1x'}, 1, page.Shape(2)));
    charts.Layout.Row = 1 + hasNote;
    for k = 1:prod(page.Shape)
        ax(k) = uiaxes(charts, 'FontSize', 12, 'Color', 'white'); %#ok<AGROW>
    end
    page.Draw(ax);
end
if hasTable
    results = uitable(pane, 'Data', page.Table, 'FontSize', 13, 'Tag', 'demo-page-table');
    results.Layout.Row = 1 + hasNote + hasChart;
    results.ColumnWidth = [{'fit'}, repmat({'auto'}, 1, width(page.Table)-1)];
end
end

function value = onOff(active)
if active
    value = 'on';
else
    value = 'off';
end
end
