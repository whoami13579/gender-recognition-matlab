function writeReportJSON(path, value)
%WRITEREPORTJSON Write a derived (regenerable) report, replacing any copy.
%   Frozen artifacts (protocol, frozen configuration) use the project's
%   finalInternal.writeJSON, which refuses to overwrite.
temporary = string(tempname(fileparts(path))) + ".json";
[id, message] = fopen(temporary, 'w', 'n', 'UTF-8');
assert(id >= 0, 'optlda:ExportFailed', '%s', message);
fprintf(id, '%s\n', jsonencode(value, 'PrettyPrint', true));
fclose(id);
movefile(temporary, path, 'f');
end
