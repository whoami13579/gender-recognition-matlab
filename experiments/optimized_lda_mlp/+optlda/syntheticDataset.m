function syntheticDataset(folder, numSubjects, seed)
%SYNTHETICDATASET Write labeled synthetic PNGs (two views per subject).
%   Female images have a brighter upper band; each subject has its own
%   pattern and each view adds noise, so the task is learnable but noisy.
arguments
    folder (1, 1) string
    numSubjects (1, 1) double = 16
    seed (1, 1) double = 11
end
if ~isfolder(folder)
    mkdir(folder);
end
stream = RandStream('mt19937ar', 'Seed', seed);
prefixes = ["man", "woman"];
for label = 0:1
    for subject = 1:numSubjects
        base = 60 + 80 * rand(stream, 16, 16);
        for view = 1:2
            image = base + 25 * randn(stream, 16, 16);
            image(1:6, :) = image(1:6, :) + 22 * label + 8 * randn(stream);
            imwrite(uint8(min(max(image, 0), 255)), ...
                fullfile(folder, sprintf('%s_%d_%d.png', prefixes(label + 1), subject, view)));
        end
    end
end
end
