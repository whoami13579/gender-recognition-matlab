function demoDatasetPreview(parent, preprocessor, options)
grid = uigridlayout(parent, [3 2], 'RowHeight', {36, 40, '1x'}, 'BackgroundColor', [1 1 1]);
button = uibutton(grid, 'Text', 'Select local example', 'FontSize', 14);
message = uilabel(grid, 'Text', 'Choose a local example to compare original and preprocessed pixels.', ...
    'WordWrap', 'on', 'FontSize', 13);
message.Layout.Row = 2;
message.Layout.Column = [1 2];
raw = uiaxes(grid, 'Visible', 'off');
raw.Layout.Row = 3;
preview = uiaxes(grid, 'Visible', 'off');
preview.Layout.Row = 3;
button.ButtonPushedFcn = @(~,~) choose();
if options.ImagePath ~= ""
    displayExample(options.ImagePath);
end

    function choose()
        path = options.ImagePicker(options.MenuInput, true);
        if strlength(path) == 0
            message.Text = 'Selection cancelled. You can select another image.';
            return
        end
        displayExample(path);
    end

    function displayExample(path)
        try
            path = finalInternal.resolvePath(path);
            [image, map, alpha] = imread(path);
            assert(isempty(map) && isempty(alpha), 'genderRecognition:DemoImageFormat', ...
                'Choose a direct RGB or grayscale image without an indexed palette or alpha channel.');
            processed = transformImages(preprocessor, {image}, "images");
            imshow(image, 'Parent', raw);
            raw.Toolbar.Visible = 'off';
            title(raw, 'Original', 'Visible', 'on');
            imshow(processed{1}, 'Parent', preview);
            preview.Toolbar.Visible = 'off';
            title(preview, 'Training-analysis preprocessing', 'Visible', 'on');
            message.Text = "Explicitly selected local example | " + ...
                strjoin(string(preprocessor.OutputImageSize), " × ") + " output (H × W × C)";
        catch cause
            message.Text = "Could not preprocess this image. " + cause.message;
        end
    end
end
