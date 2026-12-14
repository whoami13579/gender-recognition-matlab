function testingPredictions(parent, metadata, dataset)
%TESTINGPREDICTIONS Filter saved rows and verify the selected local image.
grid = uigridlayout(parent, [3 3], 'RowHeight', {33, 36, '1x'}, ...
    'ColumnWidth', {190, '2x', '1x'}, 'BackgroundColor', [1 1 1]);
if isempty(dataset.Predictions)
    note = uilabel(grid, 'Text', 'This artifact has no saved individual predictions.');
    note.Layout.Column = [1 3];
    return
end
methods = string({dataset.Predictions.Method});
names = demoPresentation.style(methods);
selector = uidropdown(grid, 'Items', ["All methods", names.Names], 'ItemsData', ["all", methods], ...
    'Tag', 'testing-method-filter', 'Tooltip', 'Classification method');
filter = uidropdown(grid, 'Items', ["All images", "Correct predictions", "Incorrect predictions", ...
    "Methods disagree"], 'ItemsData', ["all", "correct", "incorrect", "disagree"], ...
    'Tag', 'testing-result-filter', 'Tooltip', 'Filter predictions');
count = uilabel(grid, 'Tag', 'testing-filter-count');
note = uilabel(grid, 'Text', "Ground truth and predictions show Male or Female. Scores are raw classifier outputs with method-specific scales.", ...
    'WordWrap', 'on');
note.Layout.Column = [1 3];
predictionTable = uitable(grid, 'Tag', 'testing-prediction-table', 'FontSize', 13);
predictionTable.Layout.Column = [1 2];
ax = uiaxes(grid, 'Tag', 'testing-image-preview', 'NextPlot', 'add');
disableDefaultInteractivity(ax);
ax.Toolbar.Visible = 'off';
filenames = strings(metadata.BatchSize, 1);
if ~isempty(dataset.Samples)
    filenames = dataset.Samples.Filename;
end
selector.ValueChangedFcn = @(~, ~) render();
filter.ValueChangedFcn = @(~, ~) render();
predictionTable.CellSelectionCallback = @(~, event) preview(event.Indices);
render();

    function render()
        method = string(selector.Value);
        if method == "all"
            method = "";
        end
        rows = testingPredictionTable(dataset.Predictions, filenames, method, string(filter.Value));
        columns = string(rows.Properties.VariableNames);
        labels = ["Male"; "Female"];
        for column = columns(columns == "Ground truth" | endsWith(columns, " prediction"))
            rows.(column) = reshape(labels(1 + double(rows.(column))), [], 1);
        end
        predictionTable.Data = rows;
        predictionTable.ColumnWidth = repmat({'auto'}, 1, width(rows));
        count.Text = height(rows) + " of " + metadata.BatchSize + " images";
        message = "Select a row to preview its original image.";
        if isempty(dataset.Samples)
            message = "This legacy attempt did not store image filenames.";
        elseif ~isfolder(metadata.TestingPath)
            message = "Original testing directory unavailable. Saved predictions remain available.";
        elseif isempty(rows)
            message = "No samples match these filters.";
        end
        demoPresentation.placeholder(ax, message);
    end

    function preview(indices)
        if isempty(indices) || isempty(dataset.Samples)
            return
        end
        row = predictionTable.Data.Sample(indices(1, 1));
        sample = dataset.Samples(row, :);
        path = fullfile(metadata.TestingPath, sample.Filename);
        try
            path = finalInternal.safeArtifactPath(path);
            [pixels, map, alpha] = imread(path, 'png');
            assert(isempty(map) && isempty(alpha) && ...
                isequal([size(pixels, 1), size(pixels, 2), size(pixels, 3)], ...
                [sample.Height, sample.Width, sample.Channels]) && string(class(pixels)) == sample.PixelType);
            [~, hash] = fingerprintDecodedDataset({pixels}, sample);
            assert(hash == dataset.ImageHashes(row));
        catch
            demoPresentation.placeholder(ax, "Original image unavailable or changed. Saved prediction retained.");
            return
        end
        cla(ax);
        if size(pixels, 3) == 1
            imagesc(ax, pixels);
            colormap(ax, gray(256));
            if isinteger(pixels)
                clim(ax, [0 double(intmax(class(pixels)))]);
            else
                clim(ax, [0 1]);
            end
        else
            image(ax, pixels);
        end
        ax.YDir = 'reverse';
        axis(ax, 'image', 'off');
        title(ax, sample.Filename, 'Interpreter', 'none');
    end
end
