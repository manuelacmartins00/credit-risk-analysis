#Bibliotecas usadas
library(dplyr)
library(ggplot2)
library(caret)
library(tidyr)
library(stringr)
library(e1071)
library(nnet)
library(corrplot)
library(GGally)
library(Kendall)
library(lsr)
library(rcompanion)
library(MLmetrics)
library(rpart)
library(rpart.plot)
library(partykit)
library(pROC)
library(randomForest)


# Dataset: coloca CreditDataset.csv na mesma pasta que este script
Dados_Original <- read.csv('CreditDataset.csv',
                           sep = ",",
                           quote = "\"",
                           dec = ".",
                           header = TRUE)


Dados <- Dados_Original
#Sumário dos dados iniciais
summary(Dados)

# + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + +
### FUNÇÕES ###

# Função para a substituição dos valores vazios e NAs pela mediana do grupo
replace_na_with_median <- function(data, id_column, target_column, lower_bound, upper_bound) {
  data %>%
    group_by(.data[[id_column]]) %>%
    mutate(
      # Cálculo da mediana considerando apenas valores dentro do intervalo
      median_value = median(
        .data[[target_column]][.data[[target_column]] >= lower_bound & 
                                 .data[[target_column]] <= upper_bound], 
        na.rm = TRUE),
      # Substituição dos NAs pela mediana calculada acima
      {{ target_column }} := ifelse(.data[[target_column]] == "" | is.na(.data[[target_column]]), 
                                    median_value, 
                                    .data[[target_column]])) %>%
    ungroup() %>%
    select(-median_value)}  # Apagar a coluna criada para a mediana

# Função para a substituição dos valores remanescentes após a substituição anterior pela mediana do grupo (não há valores do grupo)
replace_na_with_given_value <- function(data, target_column, replacement_value) {
  data %>%
    mutate(
      {{ target_column }} := ifelse(is.na(.data[[target_column]]), 
                                    replacement_value, 
                                    .data[[target_column]]))}

# Função para calcular os limites dos outliers baseada no método IQR
# Cálculo do limite inferior
calculate_lower_bound <- function(data, column, multiplier = 1.5) {
  Q1 <- quantile(Dados[[column]], 0.25, na.rm = TRUE)
  Q3 <- quantile(Dados[[column]], 0.75, na.rm = TRUE)
  IQR <- Q3 - Q1
  # Definição do lower_bound para colunas que aceitam valores negativos
  lower_bound <- if (column == "Changed_Credit_Limit") Q1 - multiplier * IQR else max(0, Q1 - multiplier * IQR)}
# Cálculo do limite superior
calculate_upper_bound <- function(data, column, multiplier = 1.5) {
  Q1 <- quantile(Dados[[column]], 0.25, na.rm = TRUE)
  Q3 <- quantile(Dados[[column]], 0.75, na.rm = TRUE)
  IQR <- Q3 - Q1
  upper_bound <- Q3 + multiplier * IQR}

# Função para visualizar os outliers
plot_outliers <- function(data, column, lower_bound, upper_bound, title) {
  data <- data %>%
    mutate(OutlierStatus = ifelse(.data[[column]] < lower_bound | .data[[column]] > upper_bound, "Outliers", "Within Bounds"))
  
  p <- ggplot(data, aes(x = seq_along(.data[[column]]), y = .data[[column]])) +
    geom_point(aes(color = OutlierStatus), size = 3) +
    scale_color_manual(
      values = c("Outliers" = "red", "Within Bounds" = "black"),
      labels = c("Outliers", "Within Bounds")
    ) +
    geom_hline(yintercept = lower_bound, linetype = "dashed", color = "orange") + 
    geom_hline(yintercept = upper_bound, linetype = "dashed", color = "orange") +
    labs(title = title, x = "Index", y = column, color = "Status") +
    theme_minimal()
  
  print(p)
}

# Função para a criação de dataframe para representação dos outliers
find_outliers <- function(data, column, lower_bound, upper_bound) {
  # Filtramos os dados que contêm os outliers
  outliers_df <- data %>%
    filter(.data[[column]] < lower_bound | .data[[column]] > upper_bound)
  # Seleção de outliers distintos
  sorted_unique_outliers <- sort(unique(outliers_df[[column]]))
  return(sorted_unique_outliers)
}

summary(Dados$Credit_History_Age)

# Criação de histograma 
plot_histogram <- function(data, column, binwidth, title, overlay_normal = TRUE, x_limits = NULL) {
  # Filtrar os NAs, caso necessário
  data <- data %>% filter(!is.na(.data[[column]]))
  
  # Especificar sd e média nos valores do intervalo
  if (!is.null(x_limits)) {
    data <- data %>% filter(.data[[column]] >= x_limits[1] & .data[[column]] <= x_limits[2])
  }
  
  # Calcular a média e o desvio padrão da coluna
  mean_val <- mean(data[[column]], na.rm = TRUE)
  sd_val <- sd(data[[column]], na.rm = TRUE)
  
  # Criar o gráfico base do histograma
  p <- ggplot(data, aes_string(x = column)) + 
    geom_histogram(aes(y = ..density..), binwidth = binwidth, fill = "blue", color = "black", alpha = 0.7) +
    labs(title = title, x = column, y = "Density") +
    theme_minimal()
  
  # Adicionar limites de x se necessário
  if (!is.null(x_limits)) {
    p <- p + coord_cartesian(xlim = x_limits)
  }
  
  # Adicionar a curva normal se necessário
  if (overlay_normal) {
    # Definir o intervalo para a curva normal com base nos limites de x, se fornecidos
    if (!is.null(x_limits)) {
      # Se x_limits estiver definido, use esse intervalo para normal_range
      normal_range <- seq(x_limits[1], x_limits[2], length.out = 100)
    } else {
      # Se x_limits não estiver definido, use o intervalo dos dados
      normal_range <- seq(min(data[[column]], na.rm = TRUE), max(data[[column]], na.rm = TRUE), length.out = 100)
    }
    
    # Criar um dataframe para a curva normal dentro do intervalo de x
    normal_data <- data.frame(
      x = normal_range,
      y = dnorm(normal_range, mean = mean_val, sd = sd_val)
    )
    
    # Adicionar a curva normal como plotline restrita a x_limits
    p <- p + geom_line(data = normal_data, aes(x = x, y = y), color = "red", linetype = "dashed", size = 1)
  }
  
  print(p)
}

# Criação de Gráfico de barras
plot_bar <- function(data, column, title) {
  summary_df <- data %>%
    group_by(.data[[column]]) %>%
    summarise(Count = n(), .groups = 'drop')
  
  ggplot(summary_df, aes(x = .data[[column]], y = Count, fill = .data[[column]])) +
    geom_bar(stat = "identity") +
    labs(title = title, x = column, y = "Count") +
    theme_minimal() +
    theme(legend.position = "none")
}

# Criação de Box Plot
plot_boxplot <- function(data, column, lower_bound, upper_bound, q1, median, mean, q3, title) {
  p <- ggplot(data, aes(y = !!sym(column))) +  # Use aes() with sym()
    geom_boxplot(outlier.color = "red", fill = "lightblue") +
    geom_hline(yintercept = lower_bound, linetype = "dashed", color = "pink") + 
    geom_hline(yintercept = upper_bound, linetype = "dashed", color = "pink") +
    geom_hline(yintercept = q1, linetype = "dotted", color = "blue", size = 1) +
    geom_hline(yintercept = median, linetype = "solid", color = "cyan", size = 1.2) +
    geom_hline(yintercept = mean, linetype = "solid", color = "orange", size = 1.2) +
    geom_hline(yintercept = q3, linetype = "dotted", color = "blue", size = 1) +
    labs(title = title, x ="Column", y = "Values") +
    theme_minimal() +
    annotate("text", x = 1, y = q1, label = "Q1", vjust = -0.3, hjust = 1.2, color = "blue") +
    annotate("text", x = 1, y = lower_bound, label = "Lower Bound", vjust = -0.2, hjust = 1.2, color = "pink") +
    annotate("text", x = 1, y = upper_bound, label = "Upper Bound", vjust = -0.2, hjust = 1.2, color = "pink") +
    annotate("text", x = 1, y = median, label = "Median", vjust = +1.2, hjust = 1.2, color = "cyan") +
    annotate("text", x = 1, y = mean, label = "Mean", vjust = -1, hjust = 1.2, color = "orange") +
    annotate("text", x = 1, y = q3, label = "Q3", vjust = -0.3, hjust = 1.2, color = "blue")
  
  print(p)
}

# Função para substituição dos outliers pelo primeiro valor associada ao Customer_ID que não seja outlier
replace_outliers <- function(data, id_column, target_column, lower_bound, upper_bound) {
  data %>%
    group_by(.data[[id_column]]) %>%
    mutate({{ target_column }} := ifelse(.data[[target_column]] < lower_bound | .data[[target_column]] > upper_bound,
                                         # Substituir pelo primeiro valor do grupo que não seja outlier
                                         ifelse(
                                           any(.data[[target_column]] >= lower_bound & .data[[target_column]] <= upper_bound),
                                           first(.data[[target_column]][.data[[target_column]] >= lower_bound & .data[[target_column]] <= upper_bound]),
                                           .data[[target_column]]),
                                         # Manter o valor original se o valor não pertencer ao conjunto dos outliers
                                         .data[[target_column]])) %>%
    ungroup()}

# Função para substituição dos outliers pela mediana do grupo
replace_outliers_with_median <- function(data, id_column, target_column, lower_bound, upper_bound, overall_median) {
  data %>%
    group_by(.data[[id_column]]) %>%
    mutate(
      # Cálculo da mediana para o grupo excluíndo os outliers
      median_value = ifelse(any(.data[[target_column]] <= upper_bound & .data[[target_column]] >= lower_bound), 
                            median(.data[[target_column]][.data[[target_column]] <= upper_bound & .data[[target_column]] >= lower_bound], na.rm = TRUE), 
                            overall_median),  # Caso não seja possível associar a linha a um grupo, usa-se a mediana geral da variável
      # Substituir os valores dos outliers com a mediana Replace outlier values with the calculated median for the group
      {{ target_column }} := ifelse(.data[[target_column]] < lower_bound | .data[[target_column]] > upper_bound, 
                                    median_value, 
                                    .data[[target_column]])
    ) %>%
    ungroup() %>%
    select(-median_value)}  # Remoção da coluna criada para a mediana

# Função para calcular a moda
get_mode <- function(x) {
  # Remove valores NA
  x <- na.omit(x)
  # Obter o valor mais frequente
  uniq_x <- unique(x)
  mode_value <- uniq_x[which.max(tabulate(match(x, uniq_x)))]
  return(mode_value)}

# Função para substituir valores NA pela moda
replace_na_with_mode <- function(data, id_column, target_column) {
  data %>%
    group_by(.data[[id_column]]) %>%
    mutate(
      # Cálculo da moda do grupo, ignorando valores NA
      mode_value = get_mode(.data[[target_column]]),
      # Substituição de NAs e strings vazias pela moda calculada acima
      {{ target_column }} := ifelse(.data[[target_column]] == "" | is.na(.data[[target_column]]), 
                                    mode_value, 
                                    .data[[target_column]])) %>%
    ungroup() %>%
    select(-mode_value)}  # Remove a coluna temporária da moda


# Função para vermos o heatmap, e também a percentagem de correlações fora dos intervalos definidos:
plot_corr_heatmap <- function(data, corr_limits, exclude_columns = NULL, method = "pearson") {
  # Seleção apenas das colunas numéricas:
  numeric_columns <- data[, sapply(data, is.numeric) | sapply(data, is.integer)]
  
  # Remoção das colunas (caso necessário):
  if (!is.null(exclude_columns)) {
    numeric_columns <- numeric_columns[, !colnames(numeric_columns) %in% exclude_columns]
  }
  
  # Cálculo da matriz de correlação utilizando o método especificado (Pearson por defeito):
  cor_matrix <- cor(numeric_columns, use = "complete.obs", method = method)
  corrplot(cor_matrix, 
           method = "color", 
           col = colorRampPalette(c("blue", "white", "red"))(200),
           addCoef.col = "black", 
           tl.col = "black", 
           tl.pos = "lt",       # Position labels on bottom left
           tl.srt = 90,         # Rotate labels to vertical orientation
           number.cex = 0.7,  
           cex.main = 1.2,  
           tl.cex = 0.7,    
           cl.cex = 0.8)   
  title_text <- paste("Correlation Heatmap -", method, "method")
  mtext(title_text, side = 3, line = 2, cex = 2, font = 2, adj = 0.5)
  
  # Remoção de valores duplicados ("espelho" do heatmap), calcula o total de correlações únicas 
  # e identifica os pares fora dos limites definidos:
  cor_matrix[lower.tri(cor_matrix, diag = TRUE)] <- NA
  high_correlation_pairs <- which(cor_matrix > corr_limits[2] | cor_matrix < corr_limits[1], arr.ind = TRUE)
  
  # Extrair os valores das correlações e os nomes das variáveis correspondentes:
  correlation_values <- cor_matrix[high_correlation_pairs]
  var1 <- rownames(cor_matrix)[high_correlation_pairs[, 1]]
  var2 <- colnames(cor_matrix)[high_correlation_pairs[, 2]]
  
  # Criação de uma tabela para armazenar os pares com correlação fora dos limites:
  high_corr_df <- data.frame(Variable1 = var1, 
                             Variable2 = var2, 
                             Correlation = correlation_values)
  
  # Remoção dos pares duplicados ("espelho" do Heatmap):
  high_corr_df <- high_corr_df[!duplicated(t(apply(high_corr_df[, c("Variable1", "Variable2")], 1, sort))), ]
  
  if (nrow(high_corr_df) == 0) {
    print("No significant correlations found within the given limits.")
    return(NULL)  # Return NULL or a specific message, depending on what you prefer
  }
  
  # Cálculo do número e percentagem de correlações fora dos limites:
  outside_limits_count <- nrow(high_corr_df)
  total_correlations <- (ncol(numeric_columns) * (ncol(numeric_columns) - 1)) / 2
  outside_limits_percentage <- (outside_limits_count / total_correlations) * 100
  
  print(paste("Intervals (", corr_limits[1], ",", corr_limits[2], "):", 
              "Number of correlations found:", outside_limits_count, 
              "/", total_correlations, 
              "(", round(outside_limits_percentage, 2), "%)"))
  return(high_corr_df)
}


############### ANÁLISE EXPLORATÓRIA DOS DADOS ###############

# De forma a verificar valores não numéricos nas colunas, fizemos o seguinte código,
# que mostra, para cada coluna, uma lista de todos os valores em questão. Limitamos os resultados para cada
# coluna a 30 para não termos a consola cheia de resultados:
for (coluna in colnames(Dados)) {
  valores_nao_numericos <- unique(Dados[[coluna]][!grepl("^[0-9]*\\.?[0-9]+$", Dados[[coluna]])])
  if (length(valores_nao_numericos) > 0) {
    cat("Valores não numéricos encontrados na coluna", coluna, ":\n")
    print(head(valores_nao_numericos, 30))
  } else {
    cat("Todos os valores na coluna", coluna, "são numéricos.\n")
  }
  # Separador para o print:
  cat("\n***************************************************\n\n")
}



############### TRATAMENTO E LIMPEZA DOS DADOS ###############

Dados <- Dados %>%
  # Remoção dos caracteres não desejados e transformação dos dados para numéricos
  mutate(
    Age = as.numeric(gsub("_", "", Age)),
    Annual_Income = round(as.numeric(gsub("_", "", Annual_Income)), digits = 2),
    Monthly_Inhand_Salary = round(as.numeric(gsub("_", "", Dados$Monthly_Inhand_Salary)), digits = 2),
    Num_Bank_Accounts = as.numeric(gsub("_", "", Num_Bank_Accounts)),
    Num_of_Loan = as.numeric(gsub("_", "", Num_of_Loan)),
    # Visto que a variável é expressa em percentagem, dividimos por 100 para normalizar os dados
    Changed_Credit_Limit = round(as.numeric(gsub("_", "", Changed_Credit_Limit)), digits = 2) / 100,
    Num_of_Delayed_Payment = as.numeric(gsub("_", "", Num_of_Delayed_Payment)),
    Credit_Mix = gsub("_", "", Credit_Mix),
    Outstanding_Debt = as.numeric(gsub("_", "", Outstanding_Debt)),
    Delay_from_due_date = as.numeric(Delay_from_due_date),
    Num_Credit_Inquiries = as.numeric(Num_Credit_Inquiries),
    Credit_History_Age = (as.numeric(str_extract(Credit_History_Age, "\\d+")) * 365) + 
      (as.numeric(str_extract(str_extract(Credit_History_Age, "and \\d+"), "\\d+")) * 30),
    Total_EMI_per_month = round(Total_EMI_per_month, digits = 2),
    Amount_invested_monthly = gsub("__10000__", "", Amount_invested_monthly),
    Amount_invested_monthly = as.numeric(Amount_invested_monthly),
    Amount_invested_monthly = round(Amount_invested_monthly, digits = 2),
    Payment_Behaviour = gsub("!@9#%8", "", Payment_Behaviour),
    Payment_Behaviour = ifelse(Payment_Behaviour == "", NA, Payment_Behaviour),
    Monthly_Balance = ifelse(Monthly_Balance == "", NA, Monthly_Balance),
    Monthly_Balance = ifelse(grepl("_", Monthly_Balance), NA, Monthly_Balance),
    Monthly_Balance = as.numeric(Monthly_Balance),
    Monthly_Balance = round(Monthly_Balance, digits = 2),
    Num_Credit_Card = as.numeric(Num_Credit_Card),
    ID = as.numeric(ID)
  )

#Mutação dos valores vazios/estranhos Occupation e TOL por Customer_ID (groupby não pode estar dentro do mutate)
Dados<-Dados%>%
  group_by(Customer_ID) %>%
  mutate(Occupation = ifelse(Occupation == "_______", first(Occupation[Occupation != "_______"]), Occupation)) %>%
  mutate(Occupation = ifelse(Occupation == "", first(Occupation[Occupation != ""]), Occupation)) %>%
  mutate(Type_of_Loan = ifelse(Type_of_Loan == "", first(Type_of_Loan[Type_of_Loan != ""]), Type_of_Loan)) %>%
  ungroup()

#Nº de entries com TOL Not Specified
Not_Specified_TOL1 <- Dados %>%
  filter(Type_of_Loan == "Not Specified") %>%
  nrow()
print(Not_Specified_TOL1)

#Confirmar que não há valores diferentes de Occupation para o mesmo Customer_ID
Dados %>%
  group_by(Customer_ID) %>%
  filter(n_distinct(Occupation) > 1) %>%
  ungroup()

#Eliminamos a coluna Name, visto que a coluna Customer_ID contém os dados todos e será usada para a análise posterior
Dados$Name <- NULL
Dados$SSN <- NULL

### MONTH ###
sort(unique(Dados$Month))

#Labelling
Dados <- Dados %>%
  mutate(Month = case_when(
    Month == "January" ~ "1",
    Month == "February" ~ "2",
    Month == "March" ~ "3",
    Month == "April" ~ "4",
    Month == "May" ~ "5",
    Month == "June" ~ "6",
    Month == "July" ~ "7",
    Month == "August" ~ "8"
  ))
unique(Dados$Month)

Dados$Month = as.numeric(Dados$Month)


### COLUNA AGE ###
# O limite inferior é definido como sendo 18 (BPI/ActivoBank), pois esta é a idade mínima para um pedido de empréstimo na América
# No caso do limite superior, e com base na análise dos dados, este parece ser o limite superior mais realista (limite de idade costuma ser 70 BPI/ActivoBank mas nos States não encontro nada sobre limite máximo)
# A utilização do multiplier, neste caso, não parece aplicar-se, pois definindo-o como 2 (o que já é elevado),
# o limite superior estava a ser definido como 68 (o que é baixo), fazendo com que a idade máxima do conjunto de dados
# fosse 56
Age_lower_bound <- 18
Age_upper_bound <- 95
Age_q1 <- quantile(Dados$Age, 0.25, na.rm = TRUE)
Age_median <- median(Dados$Age, na.rm = TRUE)
Age_q3 <- quantile(Dados$Age, 0.75, na.rm = TRUE)
Age_mean <- mean(Dados$Age, na.rm = TRUE)

#Visualização dos outliers pela função definida acima
Age_outliers <- plot_outliers(Dados, "Age", Age_lower_bound, Age_upper_bound, "Age Outliers")

# Análise dos outliers pelo dataframe
(outliers_df_Age <- find_outliers(Dados,"Age", Age_lower_bound, Age_upper_bound))

# Contagem de outliers
Age_outliers_count <- Dados %>%
  filter(Age < Age_lower_bound | Age > Age_upper_bound) %>%
  nrow()
(Age_outliers_count)

# Substituição dos outliers pelo primeiro valor não outlier associado ao grupo
Dados <- replace_outliers(Dados, "Customer_ID", "Age", Age_lower_bound, Age_upper_bound)

# Recontagem de outliers, após substituição
Age_outliers_recount <- Dados %>%
  filter(Age < Age_lower_bound | Age > Age_upper_bound) %>%
  nrow()
(Age_outliers_recount)

#Visualização dos outliers pela função definida acima
Age_outliers <- plot_outliers(Dados, "Age", Age_lower_bound, Age_upper_bound, "Age Outliers")

# Análise dos outliers pelo dataframe
(outliers_df_Age <- find_outliers(Dados,"Age", Age_lower_bound, Age_upper_bound))

# Cálculo da idade mediana
median_age <- median(Dados$Age[Dados$Age >= Age_lower_bound & Dados$Age <= Age_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Age = ifelse(Age < Age_lower_bound | Age > Age_upper_bound, median_age, Age))

summary(Dados$Age)

# Criação de nova dataframe para representação dos dados já sem outliers, e representação da distribuição da variável após atualização,
# identificando os "outliers" aceitáveis, com base nos limites que definimos anteriormente, com a representação destes limites, do 1.º quartil (Q1), 
# da mediana e do 3.º quartil (Q3)
new_age_data_frame <- data.frame(Age = Dados$Age)

# Atualização dos valores de média, mediana, Q1 e Q3
Age_q1 <- quantile(Dados$Age, 0.25, na.rm = TRUE)
Age_median <- median(Dados$Age, na.rm = TRUE)
Age_q3 <- quantile(Dados$Age, 0.75, na.rm = TRUE)
Age_mean <- mean(Dados$Age, na.rm = TRUE)

# Representação gráfica em Box Plot
Age_boxplot<- plot_boxplot(new_age_data_frame, "Age", Age_lower_bound, Age_upper_bound, 
                           Age_q1, Age_median, Age_mean, Age_q3, 
                           title = "Box Plot of Age without Outliers")

# Representação gráfica em histograma
Age_histogram<- plot_histogram(Dados, "Age", binwidth = 2, title = "Histogram of Age", overlay_normal = TRUE)

# Criamos agora grupos etários
Dados <- Dados %>%
  mutate(Age_Group = case_when(
    Age >= 18 & Age <= 25 ~ "18-25",
    Age >= 26 & Age <= 35 ~ "26-35",
    Age >= 36 & Age <= 45 ~ "36-45",
    Age >= 46 & Age <= 55 ~ "46-55",
    Age >= 56 & Age <= 65 ~ "56-65",
    Age > 65 ~ "65+"
  ))

# Representação gráfica da idade por intervalos
Age_barplot<- plot_bar(Dados, "Age_Group", "Count of Individuals by Age Group")

Dados <- Dados %>%
  mutate(
    Age_Group = case_when(
      Age_Group == "18-25" ~ 1,
      Age_Group == "26-35" ~ 2,
      Age_Group == "36-45" ~ 3,
      Age_Group == "46-55" ~ 4,
      Age_Group == "56-65" ~ 5,
      Age_Group == "65+" ~ 6
    )
  )

# Age_Group em numérico ordinal
Dados$Age_Group <- as.numeric(factor(Dados$Age_Group, levels = c("1", "2", "3", "4", "5", "6")))


### COLUNA OCCUPATION ###

#Contagem dos NA (56), pois não havia Occupation disponível noutras linhas para a substituição do campo com "_______" (56 NA entries)
(na_count_Occupation <- sum(is.na(Dados$Occupation)))
na_Occupation <- Dados %>%
  filter(is.na(Occupation))
(na_Occupation)

#Encontrar moda e substituição dos NA na Occupation pela moda X 
#Occupation_mode <- get_mode(Dados$Occupation)
#Dados <- Dados %>%
#mutate(Occupation = if_else(is.na(Occupation), Occupation_mode, Occupation))

#Substituir NA com Not Specified
Dados <- Dados %>%
  mutate(Occupation = replace_na(Occupation, "Not_Specified"))

#Definimos one hot - dummy encoding para a variável e integramos as novas colunas na base de dados Dados
dummy <- dummyVars(" ~ Occupation", data = Dados)
Occupation_df <- data.frame(predict(dummy, newdata = Dados))
Dados <- cbind(Dados, Occupation_df)
Dados$OccupationNot_Specified <- NULL

### COLUNA ANNUAL INCOME ###

#Contagem dos NA (0), pois não havia Occupation disponível noutras linhas para a substituição do campo com "_"
(na_count_Annual_Income <- sum(is.na(Dados$Annual_Income)))
na_Annual_Income <- Dados %>%
  filter(is.na(Annual_Income))
(na_Annual_Income) #entries
(na_count_Annual_Income) #nº NAs

#IQR (2861 outliers)
AI_lower_bound<- calculate_lower_bound(Dados, "Annual_Income", multiplier = 1.5)
AI_upper_bound<- calculate_upper_bound(Dados, "Annual_Income", multiplier = 1.5)

# Função para visualizar os outliers 
AI_plot_outliers <- plot_outliers(Dados, "Annual_Income", AI_lower_bound, AI_upper_bound, "AI Outliers ") 
print( AI_plot_outliers)

#Quantis
AI_q1 <- quantile(Dados$Annual_Income, 0.25, na.rm = TRUE)
AI_q3 <- quantile(Dados$Annual_Income, 0.75, na.rm = TRUE)

#Média AI
AI_mean<-mean(Dados$Annual_Income)

# Cálculo mediana AI
AI_median <- median(Dados$Annual_Income[Dados$Annual_Income >= AI_lower_bound 
                                        & Dados$Annual_Income <= AI_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- replace_outliers_with_median(Dados, "Occupation", "Annual_Income", AI_lower_bound, AI_upper_bound, AI_median)

#Média AI pós-correção outliers
AI_mean_corrected<-mean(Dados$Annual_Income)

# BoxPlot AI
AI_boxplot <- plot_boxplot(Dados, "Annual_Income", AI_lower_bound, AI_upper_bound, AI_q1, AI_median, AI_mean, AI_q3, "AI Boxplot")

# Criação de income brackets
#Dados <- Dados %>%
#mutate(Annual_Income_Brackets = case_when(
#Annual_Income >= 0 &  Annual_Income <= 11600 ~ "1st bracket",
#Annual_Income >= 11600 &  Annual_Income <= 47150 ~ "2nd bracket",
#Annual_Income >= 47151 &  Annual_Income <= 100525 ~ "3rd bracket",
#Annual_Income >= 100526 &  Annual_Income <= 191950 ~ "4th bracket",
#Annual_Income >= 191951 &  Annual_Income <= 243725 ~ "5th bracket",
#Annual_Income >= 243726 &  Annual_Income <= 609350 ~ "6th bracket",
#Annual_Income >609351 ~ "7th bracket"
#))
summary(Dados$Annual_Income)


### COLUNA MONTHLY INHAND SALARY ###

#Contagem dos na_MIS (7523 obs c/ NA MIS)
(na_count_MIS <- sum(is.na(Dados$Monthly_Inhand_Salary)))
na_rows_MIS <- Dados %>%
  filter(is.na(Monthly_Inhand_Salary))
print(na_rows_MIS)

#IQR MIS (2861 outliers)
MIS_lower_bound <- calculate_lower_bound(Dados, "Monthly_Inhand_Salary")
MIS_upper_bound <- calculate_upper_bound(Dados, "Monthly_Inhand_Salary")

#Substituição dos valores nulos pela mediana das alterções do mesma profissão do cliente
Dados <- replace_na_with_median(Dados, "Occupation", "Monthly_Inhand_Salary", MIS_lower_bound, MIS_upper_bound)

# Função para visualizar os outliers 
MIS_plot_outliers <- plot_outliers(Dados, "Monthly_Inhand_Salary", MIS_lower_bound, MIS_upper_bound, "MIS Outliers")
print(MIS_plot_outliers)

#Quantis MIS
MIS_q1 <- quantile(Dados$Monthly_Inhand_Salary, 0.25, na.rm = TRUE)
MIS_q3 <- quantile(Dados$Monthly_Inhand_Salary, 0.75, na.rm = TRUE)

#Média MIS
MIS_mean<-mean(Dados$Monthly_Inhand_Salary, na.rm = TRUE)

# Cálculo mediana MIS
MIS_median <- median(Dados$Monthly_Inhand_Salary[Dados$Monthly_Inhand_Salary >= MIS_lower_bound 
                                                 & Dados$Monthly_Inhand_Salary <= MIS_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana MIS (por age ou occupation? ou calculado pelo AI?)
Dados <- replace_outliers_with_median(Dados, "Occupation", "Monthly_Inhand_Salary", MIS_lower_bound, MIS_upper_bound, MIS_median)

# BoxPlot MIS
MIS_boxplot <- plot_boxplot(Dados, "Monthly_Inhand_Salary", MIS_lower_bound, MIS_upper_bound, MIS_q1, MIS_median, MIS_mean, MIS_q3, "MIS Boxplot")
summary(Dados$Monthly_Inhand_Salary)


### COLUNA NUM_BANK_ACCOUNTS ###

#Contagem dos NA (0)
(na_count_NBA <- sum(is.na(Dados$Num_Bank_Accounts)))

#Contagem dos "" (0)
Null_NBA <- Dados %>%
  filter(Num_Bank_Accounts == "") %>%
  nrow()
print(Null_NBA)

#Unique values (553 entre -1 e 1798, não existe limite máximo legal
#mas para pedir empréstimo é obrigatória pelo menos uma)
unique_NBA <- Dados %>%
  select(Num_Bank_Accounts) %>%  
  distinct() %>%  
  arrange(desc(Num_Bank_Accounts)) %>%  
  head(553) 
unique_NBA
print(head(unique_NBA, 553))

#Média NBA c/ valores originais (negativos/nulos incluídos)
NBA_mean<-mean(Dados$Num_Bank_Accounts)

#IQR, cosideramos lower_bound como 1, porque para pedir um empréstimo é necessário ter pelo menos uma conta bancária
NBA_lower_bound<- 1
NBA_upper_bound<- calculate_upper_bound(Dados, "Num_Bank_Accounts", multiplier = 1.5)

# Função para visualizar os outliers 
NBA_plot_outliers <- plot_outliers(Dados, "Num_Bank_Accounts", NBA_lower_bound, NBA_upper_bound, "NBA Outliers")

#Quantis
NBA_q1 <- quantile(Dados$Num_Bank_Accounts, 0.25, na.rm = TRUE)
NBA_q3 <- quantile(Dados$Num_Bank_Accounts, 0.75, na.rm = TRUE)

#Média NBA c/ 1 em vez de -1/0
mean_NBA<-mean(Dados$Num_Bank_Accounts)

# Cálculo mediana NBA 
NBA_median <- median(Dados$Num_Bank_Accounts[Dados$Num_Bank_Accounts >= NBA_lower_bound 
                                             & Dados$Num_Bank_Accounts <= NBA_upper_bound], na.rm = TRUE)

#Histograma de NBA
NBA_plot_histogram <-plot_histogram(Dados, "Num_Bank_Accounts", 1, "Frequency NBA", TRUE, c(1, 50))

#Tabela de frequência NBA (47154/50000 estão nos top 10 valores mais frequentes)
NBA_tabela_freq <- Dados %>%
  count(Num_Bank_Accounts) %>%
  arrange(desc(n)) 
print(NBA_tabela_freq)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Num_Bank_Accounts = ifelse(Num_Bank_Accounts < NBA_lower_bound | Num_Bank_Accounts > NBA_upper_bound, NBA_median, Num_Bank_Accounts))

# BoxPlot NBA
NBA_boxplot <- plot_boxplot(Dados, "Num_Bank_Accounts", NBA_lower_bound, NBA_upper_bound, NBA_q1, NBA_median, NBA_mean, NBA_q3, "NBA Boxplot")
summary(Dados$Num_Bank_Accounts)


### COLUNA NUM_CREDIT_CARD ###

#Contagem dos NA (0)
(na_count_NCC <- sum(is.na(Dados$Num_Credit_Card)))

#Contagem dos "" (0)
Null_NCC <- Dados %>%
  filter(Num_Credit_Card == "") %>%
  nrow()
print(Null_NCC)

#Unique values(553, same as unique_NBA sem correções,
#não existe número máx legal, 1499 é irrealista mas possível
#valor mais baixo é 0, nada a apontar
summary(Dados$Num_Credit_Card)

unique_NCC <- Dados %>%
  select(Num_Credit_Card) %>%  
  distinct() %>%  
  arrange(desc(Num_Credit_Card))  
print(head(unique_NCC, 553))

#IQR 
NCC_lower_bound<- calculate_lower_bound(Dados, "Num_Credit_Card", multiplier = 1.5)
NCC_upper_bound<- calculate_upper_bound(Dados, "Num_Credit_Card", multiplier = 1.5)

# Função para visualizar os outliers 
NCC_plot_outliers<- plot_outliers(Dados, "Num_Credit_Card", NCC_lower_bound, NCC_upper_bound, "NCC Outliers")
print(NCC_plot_outliers)

#Quantis
NCC_q1 <- quantile(Dados$Num_Credit_Card, 0.25, na.rm = TRUE)
NCC_q3 <- quantile(Dados$Num_Credit_Card, 0.75, na.rm = TRUE)

#Média NCC
NCC_mean<-mean(Dados$Num_Credit_Card)

# Cálculo mediana NCC
NCC_median <- median(Dados$Num_Credit_Card[Dados$Num_Credit_Card >= NCC_lower_bound 
                                           & Dados$Num_Credit_Card <= NCC_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Num_Credit_Card = ifelse(Num_Credit_Card < NCC_lower_bound | Num_Credit_Card > NCC_upper_bound, NCC_median, Num_Credit_Card))

# Cálculo mediana NCC pós-correções
NCC_median <- median(Dados$Num_Credit_Card[Dados$Num_Credit_Card >= NCC_lower_bound 
                                           & Dados$Num_Credit_Card <= NCC_upper_bound], na.rm = TRUE)

# BoxPlot NCC
NCC_boxplot <- plot_boxplot(Dados, "Num_Credit_Card", NCC_lower_bound, NCC_upper_bound, NCC_q1, NCC_median, NCC_mean, NCC_q3, "NCC Boxplot")
summary(Dados$Num_Credit_Card)


### COLUNA INTEREST_RATE ###

#Contagem dos NA (0)
(na_count_IR <- sum(is.na(Dados$Interest_Rate)))

#Unique values(970 entre 1 e 5797, será que perdemos vírgulas? 
#mesmo 57.97 parece muito alto)
unique_IR <- Dados %>%
  select(Interest_Rate) %>%  
  distinct() %>%  
  arrange(desc(Interest_Rate))
print(head(unique_IR, 970))

#Interest_Rate máxima para cada occupation (vários têm entries com 5000 e tal interest_rate)
Max_IR_por_occupation <- Dados %>%
  group_by(Occupation) %>%              
  summarise(Max_Interest_Rate = max(Interest_Rate, na.rm = TRUE))
print(Max_IR_por_occupation)

#IQR 
IR_lower_bound<- calculate_lower_bound(Dados, "Interest_Rate", multiplier = 1.5)
IR_upper_bound<- calculate_upper_bound(Dados, "Interest_Rate", multiplier = 1.5)

# Função para visualizar os outliers 
IR_plot_outliers<- plot_outliers(Dados, "Interest_Rate", IR_lower_bound, IR_upper_bound, "IR Outliers")
print(IR_plot_outliers)

# Quantis
IR_q1 <- quantile(Dados$Interest_Rate, 0.25, na.rm = TRUE)
IR_q3 <- quantile(Dados$Interest_Rate, 0.75, na.rm = TRUE)

#Média IR
IR_mean<-mean(Dados$Interest_Rate)

# Calculo mediana IR
IR_median <- median(Dados$Interest_Rate[Dados$Interest_Rate >= IR_lower_bound 
                                        & Dados$Interest_Rate <= IR_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Interest_Rate = ifelse(Interest_Rate < IR_lower_bound | Interest_Rate > IR_upper_bound, IR_median, Interest_Rate))

# BoxPlot IR
IR_boxplot <- plot_boxplot(Dados, "Interest_Rate", IR_lower_bound, IR_upper_bound, IR_q1, IR_median, IR_mean, IR_q3, "IR Boxplot")
summary(Dados$Interest_Rate)


### COLUNA NUM_OF_LOAN ###

#Contagem dos NA (0)
(na_count_NOL <- sum(is.na(Dados$Num_of_Loan)))

#Contagem dos "" (0)
Null_NOL <- Dados %>%
  filter(Num_of_Loan == "") %>%
  nrow()
print(Null_NOL)

summary(Dados$Num_of_Loan)

#Unique values (229)
unique_NOL <- Dados %>%
  select(Num_of_Loan) %>%  
  distinct() %>%  
  arrange(Num_of_Loan)
print(head(unique_NOL, 229))

#Número de entries com NOL=-100 (1948)
Neg_NOL <- Dados %>%
  filter(Num_of_Loan == -100) %>%
  nrow()
print(Neg_NOL)

#Número de entries com NOL=0 (5426)
Null_NOL <- Dados %>%
  filter(Num_of_Loan == 0) %>%
  nrow()
print(Null_NOL)

#IQR 
NOL_lower_bound<- calculate_lower_bound(Dados, "Num_of_Loan", multiplier = 1.5)
NOL_upper_bound<- calculate_upper_bound(Dados, "Num_of_Loan", multiplier = 1.5)

# Função para visualizar os outliers 
NOL_outliers<- plot_outliers(Dados, "Num_of_Loan", NOL_lower_bound, NOL_upper_bound, "NOL Outliers")
print(NOL_outliers)

# Quantis
NOL_q1 <- quantile(Dados$Num_of_Loan, 0.25, na.rm = TRUE)
NOL_q3 <- quantile(Dados$Num_of_Loan, 0.75, na.rm = TRUE)

#Média NOL
NOL_mean<-mean(Dados$Num_of_Loan)

# Cálculo mediana NOL
NOL_median <- median(Dados$Num_of_Loan[Dados$Num_of_Loan >= NOL_lower_bound 
                                       & Dados$Num_of_Loan <= NOL_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Num_of_Loan = ifelse(Num_of_Loan < NOL_lower_bound | Num_of_Loan > NOL_upper_bound, NOL_median, Num_of_Loan))

# BoxPlot NOL
NOL_boxplot <- plot_boxplot(Dados, "Num_of_Loan", NOL_lower_bound, NOL_upper_bound, NOL_q1, NOL_median, NOL_mean, NOL_q3, "NOL Boxplot")
summary(Dados$Num_of_Loan)


###COLUNA TYPE_OF_LOAN###

#Unique Values TOL (6220)
unique_TOL_aggregate <- Dados %>%
  select(Type_of_Loan) %>%
  distinct()
print(unique_TOL_aggregate)

#Contagem dos NA (5647)
(na_count_TOL <- sum(is.na(Dados$Type_of_Loan)))

#Contagem dos "" (0)
Null_TOL <- Dados %>%
  filter(Type_of_Loan == "") %>%
  nrow()
print(Null_TOL)

#Ver se há entries sem TOL mas com TOL noutras entries 
#com o mesmo Customer_ID (0)
TOL_null_and_string <- Dados %>%
  group_by(Customer_ID) %>%
  filter(any(!is.na(Type_of_Loan) & Type_of_Loan != "") 
         & any(is.na(Type_of_Loan) | Type_of_Loan == "")) %>%
  summarise(count = n())
entries_wo_TOL_w_TOL_on_other_entries <- sum(TOL_null_and_string$count)
print(entries_wo_TOL_w_TOL_on_other_entries)

#Substituir NA com "Not Specified"
Dados <- Dados %>%
  mutate(Type_of_Loan = ifelse(is.na(Type_of_Loan), "Not Specified", Type_of_Loan))

#Unique values de qualquer tipo de loan (18 s/ contar com NA)
Unique_TOL <- Dados %>%
  mutate(TOL_split = strsplit(as.character(Type_of_Loan), ",")) %>% 
  unnest(TOL_split) %>%  
  mutate(TOL_split = trimws(TOL_split)) %>%  
  distinct(TOL_split) %>% 
  filter(TOL_split != "") %>%  
  pull(TOL_split) 
#print(Unique_TOL)
#Na verdade são só 9 + os mesmos valores com "and" 
#antes (separação por virgulas não conta(?))
#"Credit-Builder Loan"//"Home Equity Loan"//"Not Specified"//"Payday Loan"//"Student Loan"//"Debt Consolidation Loan"//"Personal Loan"//"Mortgage Loan"//"Auto Loan")

# Função para contar o número de empréstimos em cada linha
count_loans <- function(loan_string) {
  # Remove palavras como "and" e divide pelos separadores de lista (vírgula)
  loan_list <- strsplit(gsub("and", "", loan_string), ",")[[1]]
  # Remove espaços extras e conta os elementos resultantes
  length(trimws(loan_list))
}

# Aplica a função a cada linha e cria um novo vetor com o número de empréstimos
loan_counts <- sapply(Dados$Type_of_Loan, count_loans)

# Combina os resultados em um data frame, se necessário
loan_summary <- data.frame(OriginalText = Dados$Type_of_Loan, LoanCount = loan_counts)

# Exibe o resultado
print(loan_summary)

# Contagem dos NA (0)
(na_count_TOL <- sum(is.na(Dados$Type_of_Loan)))


# # Criação das colunas com One Hot Encoding:
# Dados$Type_of_Loan2 <- Dados$Type_of_Loan
# 
# unique_loan_types <- Dados %>%
#   filter(as.character(Type_of_Loan2) != "Not Specified") %>% 
#   pull(Type_of_Loan2) %>%
#   as.character() %>% 
#   gsub("and ", "", .) %>% 
#   gsub(" Loan", "", .) %>% 
#   gsub("-", "_", .) %>% 
#   strsplit(", ") %>% 
#   unlist() %>%
#   unique() 
# unique_loan_types <- gsub(" ", "_", unique_loan_types)
# 
# # Criação das colunas novas
# Dados <- Dados %>%
#   mutate(Type_of_Loan2 = strsplit(as.character(Type_of_Loan2), ", ")) %>%
#   unnest(Type_of_Loan2) %>%
#   mutate(Type_of_Loan2 = gsub("and ", "", Type_of_Loan2)) %>% 
#   mutate(Type_of_Loan2 = gsub(" Loan", "", Type_of_Loan2)) %>%  
#   mutate(Type_of_Loan2 = gsub("-", "_", Type_of_Loan2)) %>% 
#   mutate(Type_of_Loan2 = gsub(" ", "_", Type_of_Loan2)) %>% 
#   distinct() %>%  
#   mutate(value = 1) %>%
#   spread(key = Type_of_Loan2, value = value, fill = 0) 
# # Renomear as colunas para adicionar o prefixo TOL_ e formatar corretamente:
# colnames(Dados) <- ifelse(colnames(Dados) %in% unique_loan_types, 
#                           paste("TOL", tolower(colnames(Dados)), sep = "_"), 
#                           colnames(Dados))
# # Eliminando uma das colunas, para evitar a "dummy variable trap":
# Dados$TOL_not_specified <- NULL


### COLUNA DELAY_FROM_DUE_DATE ###

#Unique Values DFDD (valores neg: -5, -4, -3, -2, -1 -- valor máx 67)
unique_DFDD <- Dados %>%
  select(Delay_from_due_date) %>%
  distinct() %>%
  arrange((Delay_from_due_date))
print(unique_DFDD)

#Substituir valores negativos por 0 OU mediana (assumindo que não existem atrasos negativos)
#Não realizar este passo se acharmos que como foi pago por ex 3 dias antes do dia limite
#Dados <- Dados %>%
#mutate(Delay_from_due_date = ifelse(Delay_from_due_date %in% c(-5, -4, -3, -2, -1), 0, Delay_from_due_date))
#Dados <- Dados %>%
#mutate(Delay_from_due_date = ifelse(Delay_from_due_date %in% c(-5, -4, -3, -2, -1), DFDD_median, Delay_from_due_date))

#Contagem dos NA (0)
(na_count_DFDD <- sum(is.na(Dados$Delay_from_due_date)))

#Contagem dos "" (0)
Null_DFDD <- Dados %>%
  filter(Delay_from_due_date == "") %>%
  nrow()
print(Null_DFDD)

#IQR (1993 outliers)
DFDD_lower_bound<- calculate_lower_bound(Dados, "Delay_from_due_date", multiplier = 1.5)
DFDD_upper_bound<- calculate_upper_bound(Dados, "Delay_from_due_date", multiplier = 1.5)

## Função para visualizar os outliers 
DFDD_outliers<- plot_outliers(Dados, "Delay_from_due_date", DFDD_lower_bound, DFDD_upper_bound, "DFDD Outliers")
print(DFDD_outliers)

## Quantis
DFDD_q1 <- quantile(Dados$Delay_from_due_date, 0.25, na.rm = TRUE)
DFDD_q3 <- quantile(Dados$Delay_from_due_date, 0.75, na.rm = TRUE)

# Média DFDD
DFDD_mean <- mean(Dados$Delay_from_due_date, na.rm = TRUE)

# Cálculo mediana DFDD
DFDD_median <- median(Dados$Delay_from_due_date[Dados$Delay_from_due_date >= DFDD_lower_bound 
                                                & Dados$Delay_from_due_date <= DFDD_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Delay_from_due_date = ifelse(Delay_from_due_date < DFDD_lower_bound | Delay_from_due_date > DFDD_upper_bound, DFDD_median, Delay_from_due_date))

# BoxPlot DFDD
DFDD_plot_boxplot <- plot_boxplot(Dados, "Delay_from_due_date", DFDD_lower_bound, DFDD_upper_bound, DFDD_q1, DFDD_median, DFDD_mean, DFDD_q3, "DFDD Boxplot")

summary(Dados$Delay_from_due_date)


### COLUNA NUM_OF_DELAYED_PAYMENT ###
# Contagem dos NA da variável
sum(is.na(Dados$Num_of_Delayed_Payment))

# Cálculo da mediana da variável
mediana_variavel_Num_of_Delayed_Payment <- median(Dados$Num_of_Delayed_Payment, na.rm = TRUE)

# Cálculo dos limites dos outliers
NDP_lower_bound <- calculate_lower_bound(Dados, "Num_of_Delayed_Payment")
NDP_upper_bound <- calculate_upper_bound(Dados, "Num_of_Delayed_Payment")

#Substituição dos valores NA pela mediana do atraso do mesmo ID de cliente
Dados <- replace_na_with_median(Dados, "Customer_ID", "Num_of_Delayed_Payment", NDP_lower_bound, NDP_upper_bound)

#Substituição dos valores remanescentes pela mediana da variável
Dados <- replace_na_with_given_value(Dados, "Num_of_Delayed_Payment", mediana_variavel_Num_of_Delayed_Payment)

#Verificação da eliminação certa dos NA
sum(is.na(Dados$Num_of_Delayed_Payment))

#Visualização dos outliers pela função definida acima
NDP_outliers <- plot_outliers(Dados, "Num_of_Delayed_Payment", NDP_lower_bound, NDP_upper_bound, "Num_of_Delayed_Payment")

# Análise dos outliers pelo dataframe
(outliers_df_NDP <- find_outliers(Dados,"Num_of_Delayed_Payment", NDP_lower_bound, NDP_upper_bound))

#Após uma análise dos dados, é possível ver que os clientes que têm os outliers contêm na base de dados outras linhas sem outliers
Dados <- replace_outliers_with_median(Dados, "Customer_ID", "Num_of_Delayed_Payment", NDP_lower_bound, NDP_upper_bound, mediana_variavel_Num_of_Delayed_Payment)

summary(Dados$Num_of_Delayed_Payment)


### COLUNA CHANGED_CREDIT_LIMIT ###
summary(Dados$Changed_Credit_Limit)

#Cálculo da mediana da variável
mediana_variavel_Changed_Credit_Limit <- median(Dados$Changed_Credit_Limit, na.rm = TRUE)

# Cálculo dos limites dos outliers
CCL_lower_bound <- calculate_lower_bound(Dados, "Changed_Credit_Limit")
CCL_upper_bound <- calculate_upper_bound(Dados, "Changed_Credit_Limit")

#Substituição dos valores nulos pela mediana das alterções do mesmo ID de cliente
Dados <- replace_na_with_median(Dados, "Customer_ID", "Changed_Credit_Limit", CCL_lower_bound, CCL_upper_bound)

#Substituição dos valores remanescentes pela mediana da variável
Dados <- replace_na_with_given_value(Dados, "Changed_Credit_Limit", mediana_variavel_Changed_Credit_Limit)

#Visualização dos outliers pela função definida acima
CCL_outliers <- plot_outliers(Dados, "Changed_Credit_Limit", CCL_lower_bound, CCL_upper_bound, "Changed_Credit_Limit")

# Análise dos outliers pelo dataframe
(outliers_df_CCL <- find_outliers(Dados,"Changed_Credit_Limit", CCL_lower_bound, CCL_upper_bound))

#Após uma análise dos dados, é possível ver que os clientes que têm os outliers contêm na base de dados outras linhas sem outliers
Dados <- replace_outliers_with_median(Dados, "Customer_ID", "Changed_Credit_Limit", CCL_lower_bound, CCL_upper_bound, mediana_variavel_Changed_Credit_Limit)

summary(Dados$Changed_Credit_Limit)


### COLUNA NUM_CREDIT_INQUIRIES ###
summary(Dados$Num_Credit_Inquiries)

mediana_variavel_Num_Credit_Inquiries <- median(Dados$Num_Credit_Inquiries, na.rm = TRUE)
#Cálculo da mediana da variável

# Cálculo dos bounds
NCI_lower_bound <- calculate_lower_bound(Dados, "Num_Credit_Inquiries")
NCI_upper_bound <- calculate_upper_bound(Dados, "Num_Credit_Inquiries")

#Substituição dos valores nulos pela mediana do número de pedidos do mesmo ID de cliente
Dados <- replace_na_with_median(Dados, "Customer_ID", "Num_Credit_Inquiries", NCI_lower_bound, NCI_upper_bound)

#Substituição dos valores remanescentes pela mediana da variável
Dados <- replace_na_with_given_value(Dados, "Num_Credit_Inquiries", mediana_variavel_Num_Credit_Inquiries)

#Visualização dos outliers pela função definida acima
NCI_outliers <- plot_outliers(Dados, "Num_Credit_Inquiries", NCI_lower_bound, NCI_upper_bound, "Num_Credit_Inquiries")

# Análise dos outliers pelo dataframe
(outliers_df_NCI <- find_outliers(Dados,"Num_Credit_Inquiries", NCI_lower_bound, NCI_upper_bound))

#Após uma análise dos dados, é possível ver que os clientes que têm os outliers contêm na base de dados outras linhas sem outliers
Dados <- replace_outliers_with_median(Dados, "Customer_ID", "Num_Credit_Inquiries", NCI_lower_bound, NCI_upper_bound, mediana_variavel_Num_Credit_Inquiries)

#Verificação do sumário dos dados após a limpeza
summary(Dados$Num_Credit_Inquiries)


### COLUNA CREDIT_MIX ###

#Substituição dos valores "_" pela moda associada ao mesmo Customer_ID
Dados <- Dados %>%
  group_by(Customer_ID) %>%
  mutate(Credit_Mix = ifelse(Credit_Mix == "_", 
                             get_mode(Credit_Mix[Credit_Mix != "_"]),  #Calcular a moda dos valores que não contêm "_"
                             Credit_Mix)) %>%
  ungroup()

#Verificação dos NAs
sum(is.na(Dados$Credit_Mix))

#Definimos one hot - dummy encoding para a variável e integramos as novas colunas na base de dados Dados
dummy <- dummyVars(" ~ Credit_Mix", data = Dados)
Credit_Mix_df <- data.frame(predict(dummy, newdata = Dados))
Dados <- cbind(Dados, Credit_Mix_df)

#Removemos a coluna de Credit_Mix original  Ver o porque de aparecer mais uma chamada CreditMix 
Dados$Credit_Mix <- NULL

#Visualizamos a base de dados atualizada
head(Dados)


### COLUNA OUTSTANDING_DEBT ###
summary(Dados$Outstanding_Debt)

# Cálculo dos limites dos outliers
OD_lower_bound <- calculate_lower_bound(Dados, "Outstanding_Debt")
OD_upper_bound <- calculate_upper_bound(Dados, "Outstanding_Debt")

#Visualização dos outliers pela função definida acima
OD_outliers <- plot_outliers(Dados, "Outstanding_Debt", OD_lower_bound, OD_upper_bound, "Outstanding_Debt")

# Análise dos outliers pelo dataframe
(outliers_df_OD <- find_outliers(Dados,"Outstanding_Debt", OD_lower_bound, OD_upper_bound))

# Calculo mediana OD
OD_median <- median(Dados$Outstanding_Debt[Dados$Outstanding_Debt >= OD_lower_bound 
                                           & Dados$Outstanding_Debt <= OD_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Outstanding_Debt = ifelse(Outstanding_Debt < OD_lower_bound | Outstanding_Debt > OD_upper_bound, OD_median, Outstanding_Debt))

summary(Dados$Outstanding_Debt)


### COLUNA CREDIT_UTILIZATION_RATIO ###
summary(Dados$Credit_Utilization_Ratio)

# Cálculo dos limites dos outliers
CUR_lower_bound <- calculate_lower_bound(Dados, "Credit_Utilization_Ratio")
CUR_upper_bound <- calculate_upper_bound(Dados, "Credit_Utilization_Ratio")

#Visualização dos outliers pela função definida acima
CUR_outliers <- plot_outliers(Dados, "Credit_Utilization_Ratio", CUR_lower_bound, CUR_upper_bound, "Credit_Utilization_Ratio")

# Análise dos outliers pelo dataframe
(outliers_df_CUR <- find_outliers(Dados,"Credit_Utilization_Ratio", CUR_lower_bound, CUR_upper_bound))

# Calculo mediana CUR
CUR_median <- median(Dados$Credit_Utilization_Ratio[Dados$Credit_Utilization_Ratio >= CUR_lower_bound 
                                                    & Dados$Credit_Utilization_Ratio <= CUR_upper_bound], na.rm = TRUE)

# Substituição dos outliers pela mediana
Dados <- Dados %>%
  mutate(Credit_Utilization_Ratio = ifelse(Credit_Utilization_Ratio < CUR_lower_bound | Credit_Utilization_Ratio > CUR_upper_bound, CUR_median, Credit_Utilization_Ratio))

summary(Dados$Credit_Utilization_Ratio)


### COLUNA CREDIT_HISTORY_AGE ###
# Contagem de NA: 4475
sum(is.na(Dados$Credit_History_Age))

# Cálculo dos limites dos outliers
CHA_lower_bound <- calculate_lower_bound(Dados, "Credit_History_Age")
CHA_upper_bound <- calculate_upper_bound(Dados, "Credit_History_Age")

# Calculo mediana CHA
CHA_median <- median(Dados$Credit_Utilization_Ratio[Dados$Credit_Utilization_Ratio >= CHA_lower_bound 
                                                    & Dados$Credit_Utilization_Ratio <= CHA_upper_bound], na.rm = TRUE)

# Update dos campos vazios (NA), para os quais existe informação para o Customer_ID
Dados <- replace_na_with_median(Dados, "Customer_ID", "Credit_History_Age", CHA_lower_bound, CHA_upper_bound)

# Recontagem de NA: 58
sum(is.na(Dados$Credit_History_Age))

# Descrição dos dados da coluna
# Min.: 60; 1st Qu.: 4410; Median: 6690; Mean: 6734; 3rd Qu.: 9166; Max.: 12285
summary(Dados$Credit_History_Age)

# Substituição de NAs pela mediana para o grupo etário
Dados <- replace_na_with_median(Dados, "Age_Group", "Credit_History_Age", CHA_lower_bound, CHA_upper_bound)

# Após substituição dos NAs, verifica-se que as estatísticas descritivas permanecem praticamente inalteradas, o que demonstra que a integridade
# dos dados foi preservada. Apenas a meadiana e o 3.º quartil reduziram, mas na ordem das dezenas.
# Min.: 60; 1st Qu.: 4410; Median: 6660; Mean: 6734; 3rd Qu.: 9155; Max.: 12285
summary(Dados$Credit_History_Age)

# Representação gráfica
plot_histogram(Dados, "Credit_History_Age", binwidth = 365, title = "Histogram of Credit History (in days)", overlay_normal = TRUE)


### COLUNA Payment_of_Min_Amount ###
# Optou-se por fazer o One-Hot-Encoding desta coluna, passando assim a informação a termos três colunas numéricas não-ordinais:
dummy <- dummyVars(" ~ Payment_of_Min_Amount", data = Dados)
Payment_of_Min_Amount_df <- data.frame(predict(dummy, newdata = Dados))
Dados <- cbind(Dados, Payment_of_Min_Amount_df)
Dados$Payment_of_Min_AmountNM <- NULL


### COLUNA Total_EMI_per_month ###
# Neste caso, verifica-se que até ao percentil 90, os valores se mantêm mais ou menos homogéneos, verificando-se,
# no entanto, a presença de outliers extremos no percentil 100, com um valor máximo de 82236.00
quantile(Dados$Total_EMI_per_month, probs = seq(0, 1, 0.1)) 

#Definição dos limites para os outliers
Q1_EMI <- quantile(Dados$Total_EMI_per_month, 0.25)
Q3_EMI <- quantile(Dados$Total_EMI_per_month, 0.75)
IQR_EMI <- Q3_EMI - Q1_EMI
lower_bound_EMI <- 0
# O cálculo do limite superior mostra-se eficaz, já que assim vamos incluir valores que são superiores ao percentil 90,
# mas garantimos a exclusão de valores extremos
upper_bound_EMI <- calculate_upper_bound(Dados,"Total_EMI_per_month", multiplier = 1.5)
median_EMI <- median(Dados$Total_EMI_per_month, na.rm = TRUE)

# Criação de dataframe para representação dos dados com outliers e representação dos outliers nesta fase
# Verifica-se que existem 2177 outliers, o que representa apenas 4,3% do total dos nossos dados
outliers_df_EMI <- find_outliers(Dados, "Total_EMI_per_month", lower_bound_EMI, upper_bound_EMI)
outliers_EMI <- plot_outliers(Dados, "Total_EMI_per_month", lower_bound_EMI, upper_bound_EMI, "Scatter Plot with Outliers - EMI per month")

# Descrição:
# 1st Qu.: 30,49; Median: 69,43; 3rd Qu.: 161,56
summary(Dados$Total_EMI_per_month)

# Após uma análise dos dados, é possível ver que os clientes que têm outliers contêm na base de dados outras 
# linhas sem outliers, portanto vamos substituir os outliers pelas medianas para o cliente
Dados <- replace_outliers_with_median(Dados, "Customer_ID", "Total_EMI_per_month", lower_bound_EMI, upper_bound_EMI, median_EMI)

# Ao atualizarmos a dataframe de outliers, verificamos que não sobram valores considerados outliers
outliers_df_EMI <- find_outliers(Dados, "Total_EMI_per_month", lower_bound_EMI, upper_bound_EMI)

# Verifica-se que a distribuição não foi significativamente alterada:
# 1st Qu.: 29,03; Median: 66,15; 3rd Qu.: 131,56
summary(Dados$Total_EMI_per_month)


### COLUNA Amount_invested_monthly ###

# Sumário da variável Amount_invested_monthly - nesta fase, é importante termos em conta os dados relativos ao 1.º quartil, mediana e 3.º quartil
# 1st Qu.: 72,55; Median: 129,26; Mean:195,26; 3rd Qu.: 237,59; NAs: 4404
summary(Dados$Amount_invested_monthly)

# Visualização da distribuição dos dados excluindo NAs
plot_histogram(Dados, "Amount_invested_monthly", binwidth = 100, title = "Distribution of Amount Invested Monthly", overlay_normal = FALSE)

# Cálculo dos limites dos outliers
AIM_lower_bound <- calculate_lower_bound(Dados, "Credit_History_Age")
AIM_upper_bound <- calculate_upper_bound(Dados, "Credit_History_Age")

# Substituição de NAs pela mediana para o grupo etário
Dados <- replace_na_with_median(Dados, "Age_Group", "Amount_invested_monthly", AIM_lower_bound, AIM_upper_bound)

# Sumário da variável Amount_invested_monthly - nesta fase, é importante termos em conta os dados relativos ao 1.º quartil, mediana e 3.º quartil
# 1st Qu.: 77,31; Median: 125,80; Mean: 189,50; 3rd Qu.: 220,67
summary(Dados$Amount_invested_monthly)

# Visualização da distribuição dos dados excluindo NAs
plot_histogram(Dados, "Amount_invested_monthly", binwidth = 100, title = "Distribution of Amount Invested Monthly", overlay_normal = FALSE)


### COLUNA Payment_Behaviour ###
### EM VEZ DE AGE GROUP, TER EM CONTA SALARY GROUP OU ANNUAL INCOME GROUP

# Começamos por substituir os NAs pela moda para o respetivo cliente
Dados <- replace_na_with_mode(Dados, "Customer_ID", "Payment_Behaviour")
# Após a primeira imputação, restam 51 valores NA
sum(is.na(Dados$Payment_Behaviour))

# Os 51 sobrantes, substituímos moda para o respetivo grupo etário
Dados <- replace_na_with_mode(Dados, "Age_Group", "Payment_Behaviour")
sum(is.na(Dados$Payment_Behaviour))

# One-hot encoding: criamos 2 colunas:
# - A primeira é relativa ao nível de gasto: 1 - Low; 2 - Medium (apesar de nestes dados não se verificar); 3 - High
# - A segunda é relativa ao nível de valor de pagamentos: 1 - Small; 2 - Medium; 3 - High
Dados$Spending_Level <- ifelse(grepl("Low_spent", Dados$Payment_Behaviour), 1,
                               ifelse(grepl("Medium_spent", Dados$Payment_Behaviour), 2,
                                      ifelse(grepl("High_spent", Dados$Payment_Behaviour), 3, NA)))

Dados$Payment_Value <- ifelse(grepl("Small_value_payments", Dados$Payment_Behaviour), 1,
                              ifelse(grepl("Medium_value_payments", Dados$Payment_Behaviour), 2,
                                     ifelse(grepl("Large_value_payments", Dados$Payment_Behaviour), 3, NA)))

# Representação gráfica da distribuição de cada uma das variáveis codificadas
plot_bar(Dados, "Spending_Level", "Spending Level:\n1: Low; 3: High")
plot_bar(Dados, "Payment_Value", "Payment Value:\n1: Small; 2: Medium; 3: Large")

# Podemos, agora, apagar a coluna Payment_Behaviour
Dados$Payment_Behaviour <- NULL


### COLUNA Monthly_Balance ###
# O que se observa é o seguinte:
# Mínimo: 0,01; 1st Qu.: 269.67; Median: 337.16; Mean: 402.45; 3rd Qu.: 470.57; Max: 1576.29
# Temos, ainda, 609 campos com NA
summary(Dados$Monthly_Balance)

# Cálculo dos limites dos outliers
MB_lower_bound <- calculate_lower_bound(Dados, "Monthly_Balance")
MB_upper_bound <- calculate_upper_bound(Dados, "Monthly_Balance")

# Substituímos os NAs pelas medianas para o próprio cliente
Dados <- replace_na_with_median(Dados, "Customer_ID", "Monthly_Balance", MB_lower_bound, MB_upper_bound)

# Após esta imputação, sobram 6 NAs e observa-se o seguinte:
# Mínimo: 0,01; 1st Qu.: 269.76; Median: 337.62; Mean: 403.25; 3rd Qu.: 472.30; Max: 1576.29
# Ou seja, a integridade e distribuição dos dados manteve-se
summary(Dados$Monthly_Balance)

# Substituímos os vazios que sobram pela mediana para o mesmo grupo etário
Dados <- replace_na_with_median(Dados, "Age_Group", "Monthly_Balance", MB_lower_bound, MB_upper_bound)

# Após esta imputação sobre os restantes NAs, observa-se o seguinte:
# Mínimo: 0,01; 1st Qu.: 269.77; Median: 337.60; Mean: 403.24; 3rd Qu.: 472.26; Max: 1576.29
# Ou seja, a integridade e distribuição dos dados manteve-se
summary(Dados$Monthly_Balance)

# Excluímos as restantes variáveis que não acrescentam dados úteis ao modelo
Dados$Customer_ID <- NULL
Dados$ID <- NULL

# Transformação das restantes variáveis
Dados$Occupation <- as.factor(Dados$Occupation)
#Dados$Type_of_Loan <- as.factor(Dados$Type_of_Loan)
Dados$Credit_Score <- as.factor(Dados$Credit_Score)


############### DIVISÃO DOS CONJUNTOS TREINO/TESTE ###############

# Divisão aleatória dos dados: Treino (2/3) e Teste (1/3)
set.seed(100)
index_1 <- createDataPartition(Dados$Credit_Score, p = 0.67, list = FALSE)
train_1 <- Dados[index_1, ]
test_1 <- Dados[-index_1, ]


############### NORMALIZAÇÃO ###############

summary(train_1)
# Pré-processamento dos dados usando standartization
preProc <- preProcess(train_1, method = c("center", "scale"))

# Aplicando o pré-processamento aos dados de treino e teste
train_1_processed <- predict(preProc, train_1)
test_1_processed <- predict(preProc, test_1)


############### ESTUDO DAS CORRELAÇÕES ###############

# FEATURES NUMÉRICAS (PEARSON e SPEARMAN):

# Verificação de valores fora dos limites definidos (Pearson e Spearman):
exclude_columns <- c("ID", "Month", "Payment_Value", "Spending_Level", "Credit_MixStandard", "Credit_MixGood", 
                     "Credit_MixBad", "Credit_Mix", "Payment_of_Min_Amount", "Age_Group", "Credit_Score",
                     "Payment_of_Min_AmountYes", "Payment_of_Min_AmountNo")

# Adição (para posterior exclusão) das colunas "Occupation" na variável auxiliar exclude_columns:
occupation_columns <- grep("^Occupation", names(train_1_processed), value = TRUE)
exclude_columns <- c(exclude_columns, occupation_columns)
high_corr_pearson  <- plot_corr_heatmap(train_1_processed, corr_limits = c(-0.4, 0.4), exclude_columns = exclude_columns, method = "pearson")
high_corr_spearman <- plot_corr_heatmap(train_1_processed, corr_limits = c(-0.4, 0.4), exclude_columns = exclude_columns, method = "spearman")

# Verificação de pares de variáveis que apresentam uma diferença >= 0.1, entre os coeficientes para Pearson, e Spearman:
merged_corr <- merge(high_corr_pearson, high_corr_spearman, by = c("Variable1", "Variable2"), 
                     suffixes = c("_pearson", "_spearman"), all = TRUE)
# Cálculo da diferença absoluta entre as correlações de Pearson e Spearman:
merged_corr$correlation_diff <- abs(merged_corr$Correlation_pearson - merged_corr$Correlation_spearman)

if (any(!is.na(merged_corr$correlation_diff) & merged_corr$correlation_diff >= 0.1)) {
  print(merged_corr[!is.na(merged_corr$correlation_diff) & 
                      merged_corr$correlation_diff >= 0.1, c("Variable1", "Variable2", "correlation_diff")])
} else {
  print("No correlations found")
}


# ANÁLISE DAS VARIÁVEIS NUMÉRICAS (PEARSON e SPEARMAN):

# Verificação de valores fora dos limites definidos (Pearson e Spearman):
exclude_columns <- c("ID", "Month", "Payment_Value", "Spending_Level", "Credit_MixStandard", "Credit_MixGood", 
                     "Credit_MixBad", "Credit_Mix", "Payment_of_Min_Amount", "Age_Group", "Credit_Score",
                     "Payment_of_Min_AmountYes", "Payment_of_Min_AmountNo")

# Adição (para posterior exclusão) das colunas "Occupation" na variável auxiliar exclude_columns:
occupation_columns <- grep("^Occupation", names(train_1_processed), value = TRUE)
exclude_columns <- c(exclude_columns, occupation_columns)
high_corr_pearson  <- plot_corr_heatmap(train_1_processed, corr_limits = c(-0.4, 0.4), exclude_columns = exclude_columns, method = "pearson")
high_corr_spearman <- plot_corr_heatmap(train_1_processed, corr_limits = c(-0.4, 0.4), exclude_columns = exclude_columns, method = "spearman")

# Verificação de pares de variáveis que apresentam uma diferença >= 0.1, entre os coeficientes para Pearson, e Spearman:
merged_corr <- merge(high_corr_pearson, high_corr_spearman, by = c("Variable1", "Variable2"), 
                     suffixes = c("_pearson", "_spearman"), all = TRUE)
# Cálculo da diferença absoluta entre as correlações de Pearson e Spearman:
merged_corr$correlation_diff <- abs(merged_corr$Correlation_pearson - merged_corr$Correlation_spearman)

if (any(!is.na(merged_corr$correlation_diff) & merged_corr$correlation_diff >= 0.1)) {
  print(merged_corr[!is.na(merged_corr$correlation_diff) & 
                      merged_corr$correlation_diff >= 0.1, c("Variable1", "Variable2", "correlation_diff")])
} else {
  print("No correlations found")
}

############### ESTUDO DAS CORRELAÇÕES ###############

# ANÁLISE DAS VARIÁVEIS CATEGÓRICAS
# Variáveis categóricas não-ordinais (CRAMÉR'S V):
Occupation_df <- train_1 %>%
  select("Credit_Score", "Occupation")

TOL_df <- train_1 %>%
  select("Credit_Score", "Type_of_Loan")

PMA_df <- train_1 %>%
  select("Credit_Score", "Payment_of_Min_Amount")

#Occupation // Credit_Score V=0.03351
Tab_Occupation_CS <- table(train_1$Occupation, train_1$Credit_Score)
cramerV_Occupation <- cramerV(Tab_Occupation_CS)

cat("Cramér's V for Occupation and Credit_Score:", cramerV_Occupation, "\n")

#Heatmap
df_Occupation_CS <- as.data.frame(as.table(Tab_Occupation_CS))

ggplot(df_Occupation_CS, aes(Var1, Var2, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = paste("Heatmap of Occupation and Credit_Score\nCramér's V =", round(cramerV(Tab_Occupation_CS), 4)),
       x = "Occupation",
       y = "Credit Score",
       fill = "Frequency") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

train_1_processed$Occupation <- NULL
test_1_processed$Occupation <- NULL

#Type_of_Loan // Credit_Score V=0.6026
Tab_TOL_CS <- table(train_1$Type_of_Loan, train_1$Credit_Score)
cramerV_TOL <- cramerV(Tab_TOL_CS)

cat("Cramér's V for Type_of_Loan and Credit_Score:", cramerV_TOL, "\n")

#Heatmap
df_TOL_CS <- as.data.frame(as.table(Tab_TOL_CS))

ggplot(df_TOL_CS, aes(Var1, Var2, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = paste("Heatmap of Type_of_Loan and Credit_Score\nCramér's V =", round(cramerV(Tab_TOL_CS), 4)),
       x = "Type of Loan",
       y = "Credit Score",
       fill = "Frequency") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))


#Payment_of_Min_Amount // Credit_Score V=0.3102
Tab_PMA_CS <- table(train_1$Payment_of_Min_Amount, train_1$Credit_Score)
cramerV_PMA <- cramerV(Tab_PMA_CS)
cat("Cramér's V for Payment_of_Min_Amount and Credit_Score:", cramerV_PMA, "\n")

#Heatmap
df_PMA_CS <- as.data.frame(as.table(Tab_PMA_CS))

ggplot(df_PMA_CS, aes(Var1, Var2, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = paste("Heatmap of Payment_of_Min_Amount and Credit_Score\nCramér's V =", round(cramerV(Tab_PMA_CS), 4)),
       x = "Payment of Min Amount",
       y = "Credit Score",
       fill = "Frequency") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

train_1_processed$Payment_of_Min_Amount <- NULL
test_1_processed$Payment_of_Min_Amount <- NULL


# Correlação entre TOL e NOL n=0.963737
correlation_ratio <- function(x, y) {
  groups <- split(x, y)
  ssw <- sum(sapply(groups, function(group) sum((group - mean(group))^2)))
  ssb <- sum(sapply(groups, function(group) length(group) * (mean(group) - mean(x))^2))
  ssb / (ssw + ssb)
}

# correlation_ratio(train_1$Num_of_Loan, train_1$Type_of_Loan)
#Dado o resultado
train_1_processed$Type_of_Loan <- NULL
test_1_processed$Type_of_Loan <- NULL


# # Variáveis categóricas ordinais (Tau de Kendall):

# Tau de Kendall para Credit_Mix e Age_Group
#Credit_Score e Credit_Mix (tau = -0.433, 2-sided pvalue =< 2.22e-16)
tau_Credit_Mix <- Kendall(Dados$Credit_Score, Dados$Credit_Mix)
cat("Kendall's Tau for Credit_Score and Credit_Mix:\n")
print(tau_Credit_Mix)

#Credit_Score e Age_Group (tau = -0.0264, 2-sided pvalue =1.6042e-11)
tau_Age_Group <- Kendall(Dados$Credit_Score, Dados$Age_Group)
cat("Kendall's Tau for Credit_Score and Age_Group:\n")
print(tau_Age_Group)

#Credit_Score e Month (tau = -0.0328, 2-sided pvalue =< 2.22e-16)
tau_Month <- Kendall(Dados$Credit_Score, Dados$Month)
cat("Kendall's Tau for Credit_Score and Month:\n")
print(tau_Month)

train_1_processed$Age_Group <- NULL #Corr baixa c/ Credit_Score
train_1_processed$Credit_Mix <- NULL #Corr média-baixa c/ Credit_Score
train_1_processed$Month <- NULL #Corr baixa c/ Credit_Score
test_1_processed$Age_Group <- NULL #Corr baixa c/ Credit_Score
test_1_processed$Credit_Mix <- NULL #Corr média-baixa c/ Credit_Score
test_1_processed$Month <- NULL #Corr baixa c/ Credit_Score


############### MODELAGEM ###############
####Estudo do equilibrio do Data Set 
#Cálculo das proporções de "Poor", "Good" e "Standard" da variável alvo (Credit_Score)
prop.table(table(train_1_processed$Credit_Score)) %>% round(4)

#Representação gráfica da variável alvo (Credit_Score)
train_1_processed$Credit_Score <- as.factor(train_1$Credit_Score)

# Create the plot for Credit_Score
plot(train_1_processed$Credit_Score, 
     main = "Distribuição da Variável Credit_Score", 
     ylim = c(0, 30000),  
     xlab = "Níveis da variável Credit_Score", 
     ylab = "Nº de Observações", 
     col = "blue")

# UNDERSAMPLING E OVERSAMPLING:
# Criação de downSample
set.seed(100)
# A variável alvo é o número 18, usamos [[]] no y, pois a variável é um tibble e queremos um vetor
train_down <- downSample(x = train_1_processed[,-18], y = train_1_processed[[18]])
colnames(train_down)
# Verificação da nova estrutura de downSample
str(train_down)
print(table(train_down$Class))

# Alteração do nome Class para Credit_Score
colnames(train_down)[colnames(train_down) == "Class"] <- "Credit_Score"

# Representação gráfica da variável alvo (y) com os dados do conjunto train após o equilíbrio (train_down)
plot(train_down$Credit_Score,main = "Variável Alvo (y) - Dados de Treino após Operação de Equilíbrio (under-sampling)",
     xlab = "Valores da variável Credit Score", ylab = "nº de observações",col = "blue")

summary(train_down) #Credit_Score Good=Poor=Standard=5932

# Criação de upSample
set.seed(100)
# A variável alvo é o número 18, usamos [[]] no y, pois a variável é um tibble e queremos um vetor
train_up <- upSample(x = train_1_processed[,-18], y = train_1_processed[[18]])

# Verificação da nova estrutura de upSample
str(train_up)
print(table(train_up$Class)) #Good=17782=Poor=Standard 

# Alteração do nome Class para Credit_Score
colnames(train_up)[colnames(train_up) == "Class"] <- "Credit_Score"

# Representação gráfica da variável alvo (y) com os dados do conjunto train após o equilíbrio (train_up)
plot(train_up$Credit_Score, main = "Variável Alvo (y) - Dados de Treino após Operação de Equilíbrio (over-sampling)",
     xlab = "Valores da variável Credit Score", ylab = "nº de observações", col = "blue")

# Sumário dos dados equilibrados
summary(train_up)


### ÁRVORES DE DECISÃO #####
#Criação da árvore de decisão 
model_tree_train<-rpart(formula = Credit_Score~., data=train_down, method="class",
                  control=rpart.control(minsplit = 2))
model_tree_train

#Representação gráfica da árvore de decisão
prp(model_tree_train,main="Árvore de Decisão para Avaliação de crédito",type=2,extra=104,fallen.leaves=TRUE,roundint=FALSE)
plot(as.party(model_tree_train), main = "Árvore de Decisão para Avaliação de Crédito")
rpart.rules(model_tree_train,roundint = FALSE)

# Previsões no conjunto de treino
train_predictions_DT <- predict(model_tree_train, newdata = train_down, type = "class")

# Matriz de confusão para os dados de treino
conf_matrix_train_DT <- confusionMatrix(train_predictions_DT, train_down$Credit_Score)
print(conf_matrix_train_DT)

###Calcular a sensitivity para o conjunto treino
conf_matrix <- matrix(c(5124, 1161, 1643, 
                        159, 4379, 1410, 
                        690, 433, 2920),
                      nrow = 3, byrow = TRUE)

# Calculo dos Verdadeiros Positivos
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

###Calcular a specificity para o conjunto treino
conf_matrix <- matrix(c(5124, 1161, 1643,
                        159,  4379, 1410,
                        690,   433, 2920), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a specificity
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a specificity geral 
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))


# AUC para dados de treino
train_probs_DT <- predict(model_tree_train, newdata = train_down, type = "prob")
(multiclass_auc_train_DT <- multiclass.roc(train_down$Credit_Score, train_probs_DT))

# Resumo do Modelo de Árvore de Decisão criado (model_tree),permite determinar o nº total de nós da Árvore
model_tree_party<-as.party(model_tree_train)
model_tree_party

#Criação da árvore de decisão para o conjunto de teste
model_tree_test<-rpart(formula = Credit_Score~., data=test_1_processed, method="class",
                  control=rpart.control(minsplit = 2))
model_tree_test

#Representação gráfica da árvore de decisão conjunto de teste
prp(model_tree_test,main="Árvore de Decisão para Avaliação de crédito",type=2,extra=104,fallen.leaves=TRUE,roundint=FALSE)
plot(as.party(model_tree_test), main = "Árvore de Decisão para Avaliação de Crédito")
rpart.rules(model_tree_test,roundint = FALSE)
     
# Previsões no conjunto de teste
test_predictions_DT <- predict(model_tree_test, newdata = test_1_processed, type = "class")

# Criação da Matriz de Confusão para o conjunto de teste
conf_matrix_test_DT <- confusionMatrix(test_predictions_DT, test_1_processed$Credit_Score)
print(conf_matrix_test_DT)

###Calculo da sensitivity para o conjunto de teste
conf_matrix <- matrix(c(1958, 622, 1435, 
                        42, 2731, 1064, 
                        941, 1431, 6274),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

###Calculo da specificity para o conjunto de teste
conf_matrix <- matrix(c(1958, 622, 1435,
                        42,  2731, 1064,
                        941,   1431, 6274), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a specificity
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a specificity geral 
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# AUC para dados de teste
test_probs_DT <- predict(model_tree_test, newdata = test_1_processed, type = "prob")
(multiclass_auc_test_DT <- multiclass.roc(test_1_processed$Credit_Score, test_probs_DT))
     

### REDES NEURONAIS ###
# Passo 1: Definição dos parâmetros de cross-validation
train_control <- trainControl(
  method = "repeatedcv",  # Método de repetição de cross-validation
  number = 10,            # Número de folds
  repeats = 3,            # Número de repetições de cross-validation
  classProbs = TRUE,      # Probabilidades de classes
  summaryFunction = multiClassSummary # Métrica para avaliação de várias classes
)
# Passo 2: Treinar o modelo de rede neural
set.seed(100)
NN_model <- train(
  Credit_Score ~ .,             # Class é a variável dependente (target)
  data = train_down,            # Dados de treino
  method = "nnet",              # Método de rede neural
  trControl = train_control,    # Controle do treinamento
  linout = TRUE,                # Para problemas de regressão (não é necessário aqui se for classificação)
  trace = FALSE,                # Desativa a impressão de mensagens durante o treinamento
  tuneLength = 5                # Número de tentativas para otimizar o modelo
)

# Passo 3: Previsões e avaliação
# Previsões no conjunto de treino
NN_train_predictions <- predict(NN_model, newdata = train_down) # Previsões para dados de treino
confMat_train_NN <- confusionMatrix(NN_train_predictions, train_down$Credit_Score)
print(confMat_train_NN)

###Calcular a sensitivity para o conjunto de treino
conf_matrix <- matrix(c(4902, 778, 1187, 
                        181, 4534, 1250, 
                        890, 661, 3536),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

###Calcular a specificity para o conjunto de treino 
conf_matrix <- matrix(c(4902, 778, 1187,
                        181,  4534, 1250,
                        890,   661, 3536), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a especificidade
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a especificidade geral (joint specificity)
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# Previsões no conjunto de teste
NN_test_predictions <- predict(NN_model, newdata = test_1_processed) # Previsões para dados de teste
confMat_test_NN <- confusionMatrix(NN_test_predictions, test_1_processed$Credit_Score)
print(confMat_test_NN)

###Calcular a sensitivity para o conjunto de teste
conf_matrix <- matrix(c(2376, 618, 1817, 
                        127, 3533, 1920, 
                        438, 633, 5036),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

# Visualização da matriz de confusão - Dados de treino
train_cm_NN <- as.data.frame(confMat_train_NN$table)
ggplot(train_cm_NN, aes(Prediction, Reference, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = "Matriz de Confusão: NN (Treino)", x = "Previsto", y = "Real")

###Calcular a specificity para o conjunto de teste 
conf_matrix <- matrix(c(2376, 618, 1817,
                        127,  3533, 1920,
                        438,   633, 5036), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a especificidade
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a especificidade geral (joint specificity)
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# Visualização da matriz de confusão - Dados de teste
test_cm_NN <- as.data.frame(confMat_test_NN$table)
ggplot(test_cm_NN, aes(Prediction, Reference, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = "Matriz de Confusão: NN (Teste)", x = "Previsto", y = "Real")

# Passo 4: Calcular AUC
train_probs_NN <- predict(NN_model, train_down, type = "prob")
(multiclass_auc_train_NN <- multiclass.roc(train_down$Credit_Score, train_probs_NN))
test_probs_NN <- predict(NN_model, test_1_processed, type = "prob")
(multiclass_auc_test_NN <- multiclass.roc(test_1_processed$Credit_Score, test_probs_NN))


##### SELEÇÃO DAS FEATURES MAIS IMPORTANTES ##############

# Definindo o controlo para o RFE com validação cruzada. O 5 é o número de cross-validations estratificadas (segundo o GPT. Confirmar se é estratificada ou não):
# ctrl <- rfeControl(functions = rfFuncs, method = "cv", number = 10)
# 
# # RFE no conjunto de dados escalados com downsampling. O sizes quer dizer o número features que queremos avaliar (neste caso testei de 5 a 15):
# rfe_results <- rfe(x = train_down[, !(names(train_down) %in% c("Credit_Score"))], 
#                    y = train_down$Credit_Score,
#                    sizes = c(5:15),
#                    rfeControl = ctrl)
# 
# # Resultados da accuracy, e das variáveis mais importantes. Conseguimos ver que o número ótimo de colunas a considerar  é de 15.
# print(rfe_results)
# 
# # Colunas mais importantes:
# print(rfe_results$optVariables)
# 
# # Para ver a importância de cada coluna para o modelo, usamos o "Overall" como critério:
# unique_ranked_variables <- rfe_results$variables %>%
#   arrange(desc(Overall)) %>%
#   distinct(var, .keep_all = TRUE)
# print(unique_ranked_variables)

# Como o RFE gerava resultados diferentes para cada membro do nosso grupo, decidimos criar uma tabela auxiliar que incluísse todas as variáveis que, em comum, foram identificadas como as mais importantes:
data_list <- list(train_down = train_down, test_1_processed = test_1_processed)

# Variáveis mais importantes selecionadas:
selected_vars <- c(
  "Num_Credit_Card",
  "Delay_from_due_date",
  "Interest_Rate",
  "Total_EMI_per_month",
  "Num_of_Delayed_Payment",
  "Annual_Income",
  "Outstanding_Debt",
  "Changed_Credit_Limit",
  "Monthly_Inhand_Salary",
  "Num_Credit_Inquiries",
  "Credit_MixStandard",
  "Num_Bank_Accounts",
  "Age",
  "Credit_MixGood",
  "Credit_Score"
)
data_list <- lapply(data_list, function(x) select(x, all_of(selected_vars)))

# Train e test sets com apenas as colunas mais importantes + a variável alvo:
train_down_rfe <- data_list$train_down
test_1_processed_rfe <- data_list$test_1_processed
#NOTA IMPORTANTE: A PARTIR DE AGORA, ESTES TRAIN/TEST SETS SERÃO USADOS PARA OS MODELOS:

# Estudo da correlação das variáveis numéricas:
numeric_columns_rfe <- train_down_rfe %>%
  select(where(is.numeric)) %>%
  select(-Credit_MixGood, -Credit_MixStandard)

# Calculando a matriz de correlação
correlation <- cor(numeric_columns_rfe, use = "complete.obs", method = "spearman")  # Ignora NA e usa Spearman

# Ajustes visuais e criação do corrplot:
par(oma = c(1, 1, 1, 1))  
corrplot.mixed(
  correlation,
  order = "hclust",  
  tl.pos = "lt",     
  upper = "ellipse", 
  number.cex = 1.1,       
  tl.col = "black",
  cl.cex = 0.9,
  tl.cex = 0.9
)
mtext("Matriz de Correlações - Spearman", side = 3, line = 2, cex = 2, font = 2, adj = 0.5)

# Exclusão da coluna Monthly_Inhand_Salary, tendo em conta os resultados do RFE, e do corrplot.
train_down_rfe <- train_down_rfe %>% select(-Monthly_Inhand_Salary)
test_1_processed_rfe <- test_1_processed_rfe %>% select(-Monthly_Inhand_Salary)



################ MODELAÇÃO (COM AS COLUNAS MAIS IMPORTANTES) ####################

### REGRESSÃO LOGÍSTICA COM GRID SEARCH ###

# Passo 1: Configurar controle de treino com validação cruzada
train_control_log <- trainControl(
  method = "cv",               # Validação cruzada
  number = 10,                 # 10 folds
  classProbs = TRUE,           # Ativar probabilidades das classes
  summaryFunction = multiClassSummary # Métrica para avaliação
)

# Passo 2: Criar grade de hiperparâmetros para Grid Search
grid_log <- expand.grid(decay = c(0.01, 0.1, 0.5)) # Penalização para evitar overfitting

# Passo 3: Treinar o modelo de regressão logística com grid search
set.seed(123)
model_log_grid <- train(
  Credit_Score ~ ., 
  data = train_down_rfe,  # Use o dataset train_down_rfe
  method = "multinom",  # Usando regressão logística multinomial
  trControl = train_control_log, 
  tuneGrid = grid_log
)

# Passo 4: Avaliação
print(model_log_grid)

# Predições e Confusão - Dados de Treino
train_predictions_RL <- predict(model_log_grid, newdata = train_down_rfe)
conf_matrix_train_RL <- confusionMatrix(train_predictions_RL, train_down_rfe$Credit_Score)
print(conf_matrix_train_RL)

##Calculo da sensitivity para o conjunto de treino
conf_matrix <- matrix(c(4877, 939, 1248, 
                        158, 4042, 1199, 
                        938, 992, 3526),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

##Calculo da specificity para o conjunto de treino
conf_matrix <- matrix(c(4877, 939, 1248,
                        158,  4042, 1199,
                        938,   992, 3526), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a specificity
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a speficiticy geral 
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# Predições e Confusão - Dados de Teste
test_predictions_RL <- predict(model_log_grid, newdata = test_1_processed_rfe)
conf_matrix_test_RL <- confusionMatrix(test_predictions_RL, test_1_processed_rfe$Credit_Score)
print(conf_matrix_test_RL)

##Calculo da sensitivity para o conjunto de teste 
conf_matrix <- matrix(c(2374, 728, 1913, 
                        81, 3210, 1796, 
                        486, 846, 5064),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

##Calculo da specificity para o conjunto de teste
conf_matrix <- matrix(c(2374, 728, 1913,
                        81,  3210, 1796,
                        486,   846, 5064), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a specificity
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a specificity geral 
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# AUC para os dados
train_probs_RL <- predict(model_log_grid, newdata = train_down_rfe, type = "prob")
(multiclass_auc_train_RL <- multiclass.roc(train_down_rfe$Credit_Score, train_probs_RL))
test_probs_RL <- predict(model_log_grid, newdata = test_1_processed_rfe, type = "prob")
(multiclass_auc_RL <- multiclass.roc(test_1_processed_rfe$Credit_Score, test_probs_RL))

# Melhores parameters do modelo:
print(model_log_grid$bestTune)
print(model_log_grid$finalModel)





### FLORESTAS ALEATÓRIAS COM GRID SEARCH ###

# Passo 1: Configurar controle de treino com validação cruzada:
cv.control <- trainControl(
  method = "cv",                # Validação cruzada (cross-validation)
  number = 10,                  # Número de folds (10-fold cross-validation)
  savePredictions = "final",    # Guardar as predições de cada fold
  classProbs = TRUE,            # Ativar probabilidades das classes
  summaryFunction = multiClassSummary # Avaliar métricas para múltiplas classes
)

# Passo 2: Criar grade de hiperparâmetros para Grid Search:
grid_rf <- expand.grid(
  mtry = c(3, 4, 5),           # Número de variáveis a considerar
  splitrule = "gini",          # Critério de divisão
  min.node.size = c(1, 3, 5)      # Tamanho mínimo dos nós
)

# Passo 3: Treinar o modelo de floresta aleatória com grid search:
set.seed(123)
model_rf_grid <- train(
  Credit_Score ~ ., 
  data = train_down_rfe,        # Use o dataset train_down_rfe
  method = "ranger", 
  trControl = cv.control,
  tuneGrid = grid_rf,
  num.trees = c(100),          # Número de árvores na floresta
  max.depth = 8           # Profundidade máxima das árvores
)

# Passo 4: Avaliação:
print(model_rf_grid)

# Predições e Confusão - Dados de Treino:
train_predictions_FA <- predict(model_rf_grid, newdata = train_down_rfe)
conf_matrix_train_FA <- confusionMatrix(train_predictions_FA, train_down_rfe$Credit_Score)
print(conf_matrix_train_FA)

# Predições e Confusão - Dados de Teste:
test_predictions_FA <- predict(model_rf_grid, newdata = test_1_processed_rfe)
conf_matrix_test_FA <- confusionMatrix(test_predictions_FA, test_1_processed_rfe$Credit_Score)
print(conf_matrix_test_FA)

# AUC para os dados de treino:
train_probs_FA <- predict(model_rf_grid, newdata = train_down_rfe, type = "prob")
(multiclass_auc_train_FA <- multiclass.roc(train_down_rfe$Credit_Score, train_probs_FA)) # AUC para múltiplas classes

# AUC para os dados de teste:
test_probs_FA <- predict(model_rf_grid, newdata = test_1_processed_rfe, type = "prob")
(multiclass_auc_test_FA <- multiclass.roc(test_1_processed_rfe$Credit_Score, test_probs_FA)) # AUC para múltiplas classes

# Melhores parameters do modelo:
print(model_rf_grid$bestTune)
print(model_rf_grid$finalModel)


### MODELO SVM (polynomial kernel) ###
# Passo 1: Treinar o modelo de SVM
SVModel <- train(Credit_Score ~ ., data = train_down_rfe,
                 method = "svmPoly",
                 trControl= train_control,
                 tuneGrid = data.frame(degree = 1,
                                       scale = 1,
                                       C = 1),
                 na.action = na.omit)

# Passo 2: Previsões e avaliação
# Previsões no conjunto de treino
SVM_train_predictions <- predict(SVModel, newdata = train_down_rfe) # Previsões para dados de treino
confMat_train_SVM <- confusionMatrix(SVM_train_predictions, train_down_rfe$Credit_Score)
print(confMat_train_SVM)

# Visualização da matriz de confusão - Dados de treino
train_cm_SVM <- as.data.frame(confMat_train_SVM$table)
ggplot(train_cm_SVM, aes(Prediction, Reference, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = "Matriz de Confusão: SVM (Treino)", x = "Previsto", y = "Real")

##Calculo da sensitivity para o conjunto de treino 
conf_matrix <- matrix(c(5014, 1034, 1371, 
                        124, 4213, 1224, 
                        835, 726, 3378),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

##Calculo da specificity do conjunto de treino
conf_matrix <- matrix(c(5014, 1034, 1371,
                        124,  4213, 1224,
                        835,   726, 3378), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a specificity
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a specificity geral 
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# Previsões no conjunto de teste
SVM_test_predictions <- predict(SVModel, newdata = test_1_processed_rfe) # Previsões para dados de teste
confMat_test_SVM <- confusionMatrix(SVM_test_predictions, test_1_processed_rfe$Credit_Score)
print(confMat_test_SVM)

# Visualização da matriz de confusão - Dados de teste
test_cm_SVM <- as.data.frame(confMat_test_SVM$table)
ggplot(test_cm_SVM, aes(Prediction, Reference, fill = Freq)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "blue") +
  labs(title = "Matriz de Confusão: SVM (Teste)", x = "Previsto", y = "Real")

##Calculo da sensitivity do conjunto de teste
conf_matrix <- matrix(c(2433, 800, 2125, 
                        78, 3345, 1860, 
                        430, 639, 4788),
                      nrow = 3, byrow = TRUE)

# Extract true positives (diagonal elements)
true_positives <- diag(conf_matrix)

# Calculate false negatives for each class (row sums minus diagonal)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calculate total true positives and false negatives
total_true_positives <- sum(true_positives)
total_false_negatives <- sum(false_negatives)

# Calculate joint sensitivity
joint_sensitivity <- total_true_positives / (total_true_positives + total_false_negatives)

# Print joint sensitivity
joint_sensitivity

##Calculo do specificity do conjunto de teste
conf_matrix <- matrix(c(2433, 800, 2125,
                        78,  3345, 1860,
                        430,   639, 4788), 
                      nrow = 3, byrow = TRUE)

# Calcular Verdadeiros Positivos (TP)
true_positives <- diag(conf_matrix)

# Calcular Falsos Positivos (FP)
false_positives <- colSums(conf_matrix) - true_positives

# Calcular Falsos Negativos (FN)
false_negatives <- rowSums(conf_matrix) - true_positives

# Calcular Verdadeiros Negativos (TN)
total_samples <- sum(conf_matrix)
true_negatives <- total_samples - (true_positives + false_positives + false_negatives)

# Função para calcular a especificidade
calculate_specificity <- function(tp, tn, fp) {
  return(tn / (tn + fp))
}

# Calcular a specificity geral 
total_fp <- sum(false_positives)
total_tn <- sum(true_negatives)

joint_specificity <- total_tn / (total_tn + total_fp)

# Imprimir os resultados
print(paste("Especificidade Geral (Joint Specificity):", round(joint_specificity, 4)))

# Passo 3: Calcular AUC
train_probs_SVM <- predict(SVModel, train_down_rfe, type = "prob")
(multiclass_auc_train_SVM <- multiclass.roc(train_down_rfe$Credit_Score, train_probs_SVM))
test_probs_SVM <- predict(SVModel, test_1_processed_rfe, type = "prob")
(multiclass_auc_test_SVM <- multiclass.roc(test_1_processed_rfe$Credit_Score, test_probs_SVM))

# Melhores parameters do modelo
print(SVModel$bestTune)
print(SVModel$finalModel)