clear;
clc;

%% Configuration / User settings

DLKCAT_ROOT = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\DLKcat_proteome_pipline\DLKcat-master\BayesianApproach';

COBRA_ROOT = ...
    'E:\Matlab\Matlab_toolbox_user\cobratoolbox';

RAVEN_ROOT = ...
    'E:\Matlab\Matlab_toolbox_user\RAVEN';

PROTEOME_FILE = fullfile( ...
    DLKCAT_ROOT, ...
    'Data', ...
    'Proteome_ref.xlsx' ...
);

OUTPUT_ROOT = ...
    'D:\A_Phd_Research_code\MulERKcat\4090_code\10_proteome_allocations_prediction\Matlab_proteome_allocation\batch_proteome_prediction';

% 与 DLKcat Figure 5e 保持一致：
% abundance < 1E-6 mg/gDW 不参与 Pearson/RMSE
ABUNDANCE_TOL = 1E-6;


%% 加入路径

addpath(COBRA_ROOT);
addpath(genpath(RAVEN_ROOT));
addpath(genpath(DLKCAT_ROOT));

if ~exist(OUTPUT_ROOT, 'dir')
    mkdir(OUTPUT_ROOT);
end

% 不在这里重新 initCobraToolbox，避免再次触发你之前的 Git 检查问题。
% 当前 MATLAB 环境应当已经完成 COBRA 初始化。
if isempty(which('optimizeCbModel'))
    error([ ...
        'COBRA Toolbox 当前没有完成初始化。' ...
        '请先运行你已经跑通的 COBRA 初始化脚本，然后再运行本脚本。' ...
    ]);
end

if isempty(which('getExchangeRxns'))
    error('RAVEN function getExchangeRxns was not found.');
end

if isempty(which('getflux'))
    error('DLKcat function getflux.m was not found.');
end

if isempty(which('calculateproteome'))
    error('DLKcat function calculateproteome.m was not found.');
end

if isempty(which('convert2panID'))
    error('DLKcat function convert2panID.m was not found.');
end


%% 设置 LP solver

fprintf('\nSetting COBRA LP solver...\n');

solverOK = changeCobraSolver('glpk', 'LP');

if ~solverOK
    error('Failed to set GLPK as COBRA LP solver.');
end

[solverName, solverOK] = getCobraSolver('LP', true);

if ~solverOK
    error('GLPK validation failed.');
end

fprintf('COBRA LP solver = %s\n', solverName);

%% 检查蛋白组参考文件

if ~exist(PROTEOME_FILE, 'file')
    error('Proteome_ref.xlsx not found:\n%s', PROTEOME_FILE);
end


%% 读取 DLKcat 官方 Proteome_ref.xlsx

[~,~,raw_proteome] = xlsread( ...
    PROTEOME_FILE, ...
    'alldata' ...
);

% 原始 Figure5e 脚本会删掉 Excel 第一行数据来源名称
raw_proteome = raw_proteome(2:end,:);

% 此时第1行为 condition，第2行为 dataset label
conditions = unique(raw_proteome(1,:), 'stable');

fprintf('\nNumber of benchmark conditions = %d\n', length(conditions));

if length(conditions) ~= 22
    warning( ...
        'Expected 22 DLKcat benchmark labels, but found %d.', ...
        length(conditions) ...
    );
end


%% 物种简称与 GEM 名称

species_id = {
    'Sce'
    'Kma'
    'Kla'
    'Yli'
};

species_name = {
    'Saccharomyces_cerevisiae'
    'Kluyveromyces_marxianus'
    'Kluyveromyces_lactis'
    'Yarrowia_lipolytica'
};


%% 检查四个 DL-ecGEM

for i = 1:length(species_name)

    emodel_file = fullfile( ...
        DLKCAT_ROOT, ...
        'Results', ...
        'ecModels', ...
        'DL', ...
        ['emodel_', species_name{i}, '_DL.mat'] ...
    );

    if ~exist(emodel_file, 'file')
        error('DL-ecGEM not found:\n%s', emodel_file);
    end

    fprintf('%s DL-ecGEM : OK\n', species_name{i});
end


%% 保存 summary 的变量

n_condition = length(conditions);

summary_condition = cell(n_condition,1);
summary_species = cell(n_condition,1);
summary_chemostat = cell(n_condition,1);
summary_media = cell(n_condition,1);
summary_oxygen = cell(n_condition,1);
summary_carbon = cell(n_condition,1);
summary_measurement = cell(n_condition,1);
summary_dataset = cell(n_condition,1);

summary_r = nan(n_condition,1);
summary_p = nan(n_condition,1);
summary_rmse = nan(n_condition,1);
summary_n = zeros(n_condition,1);


%% 正式运行 22 个 benchmark

fprintf('\n');
fprintf('============================================================\n');
fprintf('Starting DL proteome allocation benchmark\n');
fprintf('============================================================\n');


for i = 1:n_condition

    condition = conditions{i};

    fprintf('\n[%02d/%02d] %s\n', ...
        i, ...
        n_condition, ...
        condition ...
    );

    % ---------------------------------------------------------
    % condition 格式：
    % Sce_0.1_MIN_aerobic_D-glucose_gene
    %
    % 1 species
    % 2 chemostat / max
    % 3 medium
    % 4 aerobic / anaerobic
    % 5 carbon
    % 6 gene / protein / gene2
    % ---------------------------------------------------------

    code = strsplit(condition, '_');

    if length(code) ~= 6
        error('Unexpected condition format: %s', condition);
    end

    strain_id = code{1};
    chemostat = code{2};
    media = code{3};
    oxygen = code{4};
    carbon = code{5};
    measurement_type = code{6};


    %% 找到完整物种名称

    species_idx = find(strcmp(species_id, strain_id), 1);

    if isempty(species_idx)
        error('Unknown species ID: %s', strain_id);
    end

    strain = species_name{species_idx};


    %% getflux 所需目录

    inputpath = fullfile( ...
        DLKCAT_ROOT, ...
        'Results', ...
        'model_build_files', ...
        'model_bayesian', ...
        strain ...
    );

    % 对 DL state 来说这里只作为 getflux 的工作目录
    if ~exist(inputpath, 'dir')
        mkdir(inputpath);
    end


    %% FBA / ecGEM simulation

    fprintf('  Species   : %s\n', strain);
    fprintf('  Growth    : %s\n', chemostat);
    fprintf('  Medium    : %s\n', media);
    fprintf('  Oxygen    : %s\n', oxygen);
    fprintf('  Carbon    : %s\n', carbon);

    [model, sol_result] = getflux( ...
        strain, ...
        chemostat, ...
        media, ...
        oxygen, ...
        carbon, ...
        inputpath, ...
        'DL' ...
    );


    %% 根据 enzyme usage 计算蛋白质丰度

    predicted_abundance = calculateproteome( ...
        model, ...
        sol_result, ...
        model.genes ...
    );

    predicted_abundance = predicted_abundance(:);


    %% 读取当前 condition 对应的实验蛋白组

    condition_cols = ismember( ...
        raw_proteome(1,:), ...
        condition ...
    );

    raw_tmp = raw_proteome(4:end, condition_cols);

    % Figure5e 原代码：
    % Sce 使用第一列 gene
    % protein 数据需要 convert2panID
    % 其它 gene 数据使用第二列 species@Seq ID

    if strcmp(strain_id, 'Sce') || strcmp(measurement_type, 'protein')

        measured_gene = raw_tmp(:,1);

        if strcmp(measurement_type, 'protein')
            measured_gene = convert2panID(measured_gene);
        end

    else

        measured_gene = raw_tmp(:,2);

    end

    measured_abundance = cell2mat(raw_tmp(:,end));


    %% 删除空 gene / zero / NaN

    valid_gene = cellfun(@ischar, measured_gene);

    measured_gene = measured_gene(valid_gene);
    measured_abundance = measured_abundance(valid_gene);

    valid_abundance = ...
        measured_abundance > 0 & ...
        ~isnan(measured_abundance);

    measured_gene = measured_gene(valid_abundance);
    measured_abundance = measured_abundance(valid_abundance);


    %% 映射实验 abundance 到 model gene/protein

    if strcmp(strain_id, 'Sce') || strcmp(measurement_type, 'protein')

        [~, abundance_idx] = ismember( ...
            model.proteins, ...
            measured_gene ...
        );

    else

        [~, abundance_idx] = ismember( ...
            model.genes, ...
            measured_gene ...
        );

    end


    measured_model_abundance = zeros(length(model.genes),1);

    mapped = abundance_idx ~= 0;

    measured_model_abundance(mapped) = ...
        measured_abundance(abundance_idx(mapped));


    % Proteome_ref 中 abundance 是 mmol protein/gDW
    % × MW 后转换成 mg/gDW
    measured_model_abundance = ...
        measured_model_abundance .* ...
        model.MWs(1:length(model.genes));


    %% 检查预测长度

    if length(predicted_abundance) ~= length(model.genes)
        error( ...
            ['Predicted abundance length does not match model.genes.\n' ...
             'Condition: %s'], ...
            condition ...
        );
    end


    %% 保存 gene-level 结果

    gene_table = table( ...
        model.genes(:), ...
        model.proteins(:), ...
        measured_model_abundance(:), ...
        predicted_abundance(:), ...
        'VariableNames', { ...
            'Model_gene', ...
            'Model_protein', ...
            'Measured_abundance_mg_gDW', ...
            'Predicted_abundance_mg_gDW' ...
        } ...
    );

    gene_output = fullfile( ...
        OUTPUT_ROOT, ...
        [condition, '_DL_gene_level.tsv'] ...
    );

    writetable( ...
        gene_table, ...
        gene_output, ...
        'FileType', ...
        'text', ...
        'Delimiter', ...
        '\t' ...
    );


    %% 合并 paralog abundance
    % 与 Figure5e 原代码一致：
    % 相同 model.proteins 的 abundance 求和

    proteins = unique(model.proteins);

    measured_protein = zeros(length(proteins),1);
    predicted_protein = zeros(length(proteins),1);

    for j = 1:length(proteins)

        idx = ismember( ...
            model.proteins, ...
            proteins(j) ...
        );

        measured_protein(j) = ...
            sum(measured_model_abundance(idx));

        predicted_protein(j) = ...
            sum(predicted_abundance(idx));

    end


    %% 与 Figure5e 一致的 tolerance

    comparison = [
        measured_protein, ...
        predicted_protein ...
    ];

    comparison(comparison < ABUNDANCE_TOL) = 0;

    used_for_metric = ...
        comparison(:,1) > 0 & ...
        comparison(:,2) > 0 & ...
        isfinite(comparison(:,1)) & ...
        isfinite(comparison(:,2));


    %% Pearson + log10 RMSE

    measured_log10 = ...
        log10(comparison(used_for_metric,1));

    predicted_log10 = ...
        log10(comparison(used_for_metric,2));

    n_valid = length(measured_log10);

    if n_valid >= 2

        [R, P] = corrcoef( ...
            measured_log10, ...
            predicted_log10 ...
        );

        pearson_r = R(1,2);
        p_value = P(1,2);

        rmse = sqrt( ...
            mean( ...
                (measured_log10 - predicted_log10).^2 ...
            ) ...
        );

    else

        pearson_r = NaN;
        p_value = NaN;
        rmse = NaN;

    end


    %% 保存 protein-level 结果

    protein_table = table( ...
        proteins(:), ...
        measured_protein(:), ...
        predicted_protein(:), ...
        used_for_metric(:), ...
        'VariableNames', { ...
            'Protein', ...
            'Measured_abundance_mg_gDW', ...
            'Predicted_abundance_mg_gDW', ...
            'Used_for_metric' ...
        } ...
    );

    protein_output = fullfile( ...
        OUTPUT_ROOT, ...
        [condition, '_DL_protein_level.tsv'] ...
    );

    writetable( ...
        protein_table, ...
        protein_output, ...
        'FileType', ...
        'text', ...
        'Delimiter', ...
        '\t' ...
    );


    %% 当前数据集 label

    first_col = find(condition_cols, 1);

    dataset_label = raw_proteome{2, first_col};


    %% 保存 summary

    summary_condition{i} = condition;
    summary_species{i} = strain;
    summary_chemostat{i} = chemostat;
    summary_media{i} = media;
    summary_oxygen{i} = oxygen;
    summary_carbon{i} = carbon;
    summary_measurement{i} = measurement_type;
    summary_dataset{i} = dataset_label;

    summary_r(i) = pearson_r;
    summary_p(i) = p_value;
    summary_rmse(i) = rmse;
    summary_n(i) = n_valid;


    fprintf( ...
        '  n = %d | Pearson r = %.4f | RMSE = %.4f\n', ...
        n_valid, ...
        pearson_r, ...
        rmse ...
    );

end


%% 保存全部 22 个 condition 的汇总

summary_table = table( ...
    summary_condition, ...
    summary_dataset, ...
    summary_species, ...
    summary_chemostat, ...
    summary_media, ...
    summary_oxygen, ...
    summary_carbon, ...
    summary_measurement, ...
    summary_n, ...
    summary_r, ...
    summary_p, ...
    summary_rmse, ...
    'VariableNames', { ...
        'Condition', ...
        'Dataset', ...
        'Species', ...
        'Growth_condition', ...
        'Medium', ...
        'Oxygen', ...
        'Carbon_source', ...
        'Measurement_type', ...
        'N_proteins', ...
        'Pearson_r', ...
        'P_value', ...
        'RMSE_log10' ...
    } ...
);


summary_tsv = fullfile( ...
    OUTPUT_ROOT, ...
    'DLKcat_DL_proteome_prediction_summary.tsv' ...
);

writetable( ...
    summary_table, ...
    summary_tsv, ...
    'FileType', ...
    'text', ...
    'Delimiter', ...
    '\t' ...
);


summary_xlsx = fullfile( ...
    OUTPUT_ROOT, ...
    'DLKcat_DL_proteome_prediction_summary.xlsx' ...
);

writetable( ...
    summary_table, ...
    summary_xlsx ...
);


fprintf('\n');
fprintf('============================================================\n');
fprintf('All 22 DL proteome benchmark datasets finished.\n');
fprintf('============================================================\n');

fprintf('\nSummary TSV:\n%s\n', summary_tsv);
fprintf('\nSummary XLSX:\n%s\n', summary_xlsx);
fprintf('\nDetailed results:\n%s\n', OUTPUT_ROOT);