function predictionPanel(parent, loadImage, initial, pixels, processed)
% Display private image content only after explicit local selection.
grid = uigridlayout(parent, [4 2], 'RowHeight', {35, 45, '1x', 155}, ...
    'BackgroundColor', [1 1 1]);
select = uibutton(grid, 'Text', 'Select Image', 'FontSize', 14, 'Tag', 'demo-select-image');
select.Layout.Column = 1;
select.ButtonPushedFcn = @(~, ~) choose();
if isempty(loadImage)
    select.Visible = 'off';
    grid.RowHeight{1} = 1;
end
message = uilabel(grid, 'Text', 'Select a local RGB or grayscale image to run the four frozen models.', ...
    'WordWrap', 'on', 'FontSize', 14, 'Tag', 'demo-image-status');
message.Layout.Row = 2;
message.Layout.Column = [1 2];
original = uiaxes(grid, 'Visible', 'off');
original.Layout.Row = 3;
preview = uiaxes(grid, 'Visible', 'off');
preview.Layout.Row = 3;
result = uitable(grid, 'FontSize', 14, 'Tag', 'demo-image-predictions');
result.Layout.Row = 4;
result.Layout.Column = [1 2];
if nargin > 2
    displayResult(initial, pixels, processed);
end

    function choose()
        select.Enable = 'off';
        try
            [prediction, raw, transformed] = loadImage();
            if isempty(prediction)
                message.Text = 'Selection cancelled. You can select another image.';
            else
                displayResult(prediction, raw, transformed);
            end
        catch cause
            message.Text = "Could not read or classify the selected image. " + string(cause.message);
        end
        if isvalid(select)
            select.Enable = 'on';
        end
    end

    function displayResult(prediction, raw, transformed)
        s = demoPresentation.style();
        imshow(raw, 'Parent', original);
        imshow(transformed, 'Parent', preview);
        original.Toolbar.Visible = 'off';
        preview.Toolbar.Visible = 'off';
        title(original, 'Original', 'Visible', 'on');
        title(preview, 'Preprocessing for PCA + Gaussian Bayes', 'Visible', 'on');
        summary = prediction.Summary;
        [~, order] = ismember(s.Methods, summary.Method);
        result.Data = table(s.Names.', summary.CourseClass(order), summary.Score(order), ...
            summary.ScoreType(order), 'VariableNames', {'Method', 'Predicted class', 'Raw score', 'Score type'});
        result.ColumnWidth = {'fit', 'fit', 'fit', 'fit'};
        message.Text = prediction.Context + " | Course labels: male = 0, female = 1. Score > 0 predicts class 1.";
    end
end
