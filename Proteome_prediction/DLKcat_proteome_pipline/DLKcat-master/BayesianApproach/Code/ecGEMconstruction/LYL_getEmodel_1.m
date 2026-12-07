clear;
clc;

%% Configuration / User settings

DLKCAT_ROOT = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\DLKcat_proteome_pipline\DLKcat-master\BayesianApproach';

RAVEN_ROOT = ...
    'E:\Matlab\Matlab_toolbox_user\RAVEN';

species = {
    'Saccharomyces_cerevisiae'
    'Kluyveromyces_lactis'
    'Kluyveromyces_marxianus'
    'Yarrowia_lipolytica'
};


%% 加入路径

addpath(genpath(RAVEN_ROOT));
addpath(genpath(DLKCAT_ROOT));


%% 检查 model_dl 是否已经生成

model_dl_root = fullfile( ...
    DLKCAT_ROOT, ...
    'Results', ...
    'model_build_files', ...
    'model_dl' ...
);

for i = 1:length(species)

    model_file = fullfile( ...
        model_dl_root, ...
        [species{i}, '_dl.mat'] ...
    );

    if ~exist(model_file, 'file')
        error('DL model not found: %s', model_file);
    end

    fprintf('%s_dl.mat : OK\n', species{i});
end


%% 创建 getEmodel 需要的目录

result_root = fullfile(DLKCAT_ROOT, 'Results');

model_bayesian_root = fullfile( ...
    result_root, ...
    'model_build_files', ...
    'model_bayesian' ...
);

for i = 1:length(species)

    folder = fullfile( ...
        model_bayesian_root, ...
        species{i} ...
    );

    if ~exist(folder, 'dir')
        mkdir(folder);
    end
end


ecmodel_root = fullfile(result_root, 'ecModels');

folders = {
    'Classical'
    'DL'
    'Posterior_mean'
};

for i = 1:length(folders)

    folder = fullfile(ecmodel_root, folders{i});

    if ~exist(folder, 'dir')
        mkdir(folder);
    end
end


%% 进入官方 getEmodel 所在目录

ecgem_dir = fullfile( ...
    DLKCAT_ROOT, ...
    'Code', ...
    'ecGEMconstruction' ...
);

cd(ecgem_dir);

fprintf('\nStarting getEmodel...\n');


%% 生成 ecGEM

getEmodel(species);


fprintf('\n============================================\n');
fprintf('getEmodel finished.\n');
fprintf('============================================\n');


%% 检查最终 DL-ecGEM

dl_ecmodel_root = fullfile( ...
    DLKCAT_ROOT, ...
    'Results', ...
    'ecModels', ...
    'DL' ...
);

fprintf('\nChecking DL-ecGEM files...\n');

for i = 1:length(species)

    model_file = fullfile( ...
        dl_ecmodel_root, ...
        ['emodel_', species{i}, '_DL.mat'] ...
    );

    if exist(model_file, 'file')
        fprintf('%s : OK\n', model_file);
    else
        warning('Missing ecGEM: %s', model_file);
    end
end