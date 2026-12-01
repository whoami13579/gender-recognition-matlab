function showDemoPages(name, pages, options, example)
if ~options.ShowFigures
    return
end
fig = uifigure('Name', name, 'Position', [100 100 1160 690], 'Color', 'white', 'Visible', 'off');
try
    parent = fig;
    if nargin > 3
        frame = uigridlayout(fig, [1 1], 'Padding', [8 8 8 8]);
        tabs = uitabgroup(frame);
        parent = uitab(tabs, 'Title', 'Dataset overview');
        example(uitab(tabs, 'Title', 'Local example'));
    end
    demoPresentation.showPages(parent, pages, finalInternal.resolvePath(options.OutputDirectory));
    fig.Visible = 'on';
catch cause
    delete(fig);
    rethrow(cause);
end
fprintf('Figure available: %s\n', name);
end
