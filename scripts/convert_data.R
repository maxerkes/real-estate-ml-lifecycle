input_path <- "data/raw/idealista18-source/data/Madrid_Sale.rda"

load(input_path)

print(class(Madrid_Sale))
print(dim(Madrid_Sale))

madrid_df <- as.data.frame(Madrid_Sale)

output_path <- "data/raw/madrid_sale.csv"

write.csv(madrid_df,output_path,row.names = FALSE,na = "")
cat("CSV успешно сохранён:", output_path, "\n")
cat("Размер таблицы:", dim(madrid_df), "\n")