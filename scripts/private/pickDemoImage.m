function path = pickDemoImage(readInput, graphical)
% Select one local image. An empty result is a normal cancellation.
if graphical
    try
        [name, folder] = uigetfile({'*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff', ...
            'Images'; '*.*', 'All files'}, 'Choose a local image');
        path = "";
        if ~isequal(name, 0)
            path = string(fullfile(folder, name));
        end
        return
    catch cause
        fprintf(2, 'Image dialog unavailable (%s). Enter a path instead.\n', cause.message);
    end
end
path = strip(string(readInput('Local image path (blank to cancel): ')));
end
