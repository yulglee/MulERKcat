clear;
clc;

%% Configuration / User settings

DLKCAT_ROOT = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\DLKcat_proteome_pipline\DLKcat-master\BayesianApproach';

COBRA_ROOT = ...
    'E:\Matlab\Matlab_toolbox_user\cobratoolbox';

RAVEN_ROOT = ...
    'E:\Matlab\Matlab_toolbox_user\RAVEN';

modelpath = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\splitedmodel';

dbpath = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\Proteinfasta\Proteinfasta';

kcatpredictionPath = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\common_reaction_controlled\DLKcat';

species = {
    'Saccharomyces_cerevisiae'
    'Kluyveromyces_lactis'
    'Kluyveromyces_marxianus'
    'Yarrowia_lipolytica'
};


%% 初始化 COBRA Toolbox

if ~exist(COBRA_ROOT, 'dir')
    error('COBRA Toolbox folder not found: %s', COBRA_ROOT);
end

addpath(COBRA_ROOT);
cd(COBRA_ROOT);

if isempty(which('initCobraToolbox'))
    error('initCobraToolbox.m was not found: %s', COBRA_ROOT);
end

fprintf('\nInitializing COBRA Toolbox...\n');

initCobraToolbox(false, 'agent');

fprintf('COBRA Toolbox initialized.\n');


%% 加入 RAVEN Toolbox

if ~exist(RAVEN_ROOT, 'dir')
    error('RAVEN folder not found: %s', RAVEN_ROOT);
end

% COBRA 初始化后重新加入 RAVEN，避免路径被覆盖
addpath(genpath(RAVEN_ROOT));
rehash toolboxcache;

fprintf('\nChecking RAVEN...\n');

raven_function = which('getExchangeRxns');

if isempty(raven_function)
    error( ...
        ['getExchangeRxns.m was not found.\n' ...
         'Please check RAVEN installation and RAVEN_ROOT:\n%s'], ...
        RAVEN_ROOT ...
    );
end

fprintf('getExchangeRxns found:\n%s\n', raven_function);


%% 加入 DLKcat

if ~exist(DLKCAT_ROOT, 'dir')
    error('DLKcat folder not found: %s', DLKCAT_ROOT);
end

addpath(genpath(DLKCAT_ROOT));
rehash toolboxcache;

fprintf('\nDLKcat added to MATLAB path.\n');


%% 检查 DLKcat 关键函数

if isempty(which('classicDLModelGeneration'))
    error('classicDLModelGeneration.m was not found.');
end

if isempty(which('addCarbonNum'))
    error('addCarbonNum.m was not found.');
end

fprintf('classicDLModelGeneration:\n%s\n', ...
    which('classicDLModelGeneration'));

fprintf('addCarbonNum:\n%s\n', ...
    which('addCarbonNum'));


%% 设置 LP solver

fprintf('\nChecking Gurobi...\n');

gurobi_path = which('gurobi');

if isempty(gurobi_path)

    warning( ...
        ['Gurobi was not found in MATLAB path.\n' ...
         'If Gurobi is already installed, run gurobi_setup first.'] ...
    );

else

    fprintf('Gurobi found:\n%s\n', gurobi_path);

    solverOK = changeCobraSolver('gurobi', 'LP');

    if solverOK
        fprintf('COBRA LP solver = Gurobi\n');
    else
        warning('Failed to set Gurobi as COBRA LP solver.');
    end

end


%% 检查输入目录

fprintf('\nChecking input folders...\n');

if ~exist(modelpath, 'dir')
    error('Split model folder not found: %s', modelpath);
end

if ~exist(dbpath, 'dir')
    error('Protein FASTA folder not found: %s', dbpath);
end

if ~exist(kcatpredictionPath, 'dir')
    error('Kcat prediction folder not found: %s', kcatpredictionPath);
end


%% 检查四个物种对应输入文件

for i = 1:length(species)

    strain = species{i};

    split_file = fullfile( ...
        modelpath, ...
        [strain, '_split.mat'] ...
    );

    fasta_file = fullfile( ...
        dbpath, ...
        [strain, '.fasta'] ...
    );

    kcat_file = fullfile( ...
        kcatpredictionPath, ...
        [strain, '_PredictionResults.txt'] ...
    );

    fprintf('\nChecking %s\n', strain);

    if ~exist(split_file, 'file')
        error('Split model not found:\n%s', split_file);
    end

    if ~exist(fasta_file, 'file')
        error('FASTA not found:\n%s', fasta_file);
    end

    if ~exist(kcat_file, 'file')
        error('Kcat prediction file not found:\n%s', kcat_file);
    end

    fprintf('  Split model : OK\n');
    fprintf('  FASTA       : OK\n');
    fprintf('  Kcat file   : OK\n');

end


%% 最后确认 RAVEN 函数仍然可见

fprintf('\nFinal toolbox check...\n');

fprintf('getExchangeRxns:\n%s\n', ...
    which('getExchangeRxns'));

fprintf('classicDLModelGeneration:\n%s\n', ...
    which('classicDLModelGeneration'));

if isempty(which('getExchangeRxns'))
    error('getExchangeRxns disappeared from MATLAB path.');
end


%% 进入 DLKcat ecGEM construction 目录

ecgem_dir = fullfile( ...
    DLKCAT_ROOT, ...
    'Code', ...
    'ecGEMconstruction' ...
);

if ~exist(ecgem_dir, 'dir')
    error('ecGEMconstruction folder not found:\n%s', ecgem_dir);
end

cd(ecgem_dir);

fprintf('\nCurrent folder:\n%s\n', pwd);


%% 构建 MulERKcat DL model

fprintf('\n');
fprintf('============================================\n');
fprintf('Starting classicDLModelGeneration...\n');
fprintf('============================================\n');

classicDLModelGeneration( ...
    species, ...
    modelpath, ...
    dbpath, ...
    kcatpredictionPath ...
);

fprintf('\n');
fprintf('============================================\n');
fprintf('classicDLModelGeneration finished.\n');
fprintf('============================================\n');