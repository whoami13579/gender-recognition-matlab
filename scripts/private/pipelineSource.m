function [digest, revision] = pipelineSource()
% Track computational inputs, independent of commits touching presentations or docs.
root = finalInternal.root();
files = ["scripts/run_cross_validation.m"; "scripts/run_dataset_analysis.m"; ...
    "scripts/run_partition_analysis.m"; "scripts/run_pca_analysis.m"; "scripts/run_lda_analysis.m"; ...
    "scripts/run_independent_testing.m"; "scripts/run_final_training.m"];
for folder = ["data","validation","features","classifiers","pipelines","final","evaluation"]
    entries = dir(fullfile(root, "src", folder, '**', '*.m'));
    for file = entries.'
        relative = replace(extractAfter(string(fullfile(file.folder, file.name)), ...
            strlength(string(root)) + 1), filesep, "/");
        if ~contains(relative, "/+demoPresentation/") && ~startsWith(file.name, 'plot') && ...
                ~strcmp(file.name, 'saveCVFigure.m')
            files(end+1,1) = relative; %#ok<AGROW>
        end
    end
end
files = sort(files);
hashes = strings(size(files));
for k = 1:numel(files)
    content = replace(string(fileread(fullfile(root, files(k)))), sprintf('\r\n'), newline);
    hashes(k) = finalInternal.checksum(content, false);
end
digest = finalInternal.checksum([files, hashes], false);
if nargout > 1
    [ok, revision] = system(sprintf('git -C "%s" rev-parse HEAD', root));
    assert(ok == 0, 'genderRecognition:FinalRevisionUnavailable', 'Cannot record source revision.');
    revision = string(strtrim(revision));
end
end
