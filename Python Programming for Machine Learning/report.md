## 1. Tiền xử lý dữ liệu

Trong thực tế, dữ liệu thô thường gặp phải nhiều vấn đề như thiếu sót, không nhất quán và có tỷ lệ biến đổi khác nhau. Module này giúp ta làm sạch và chuẩn bị dữ liệu cho việc huấn luyện mô hình.

Đầu tiên, ta cần xử lý các giá trị thiếu trong dữ liệu. Có hai cách chính: loại bỏ các cột có quá nhiều giá trị thiếu (ví dụ trên 60%) và điền các giá trị thiếu còn lại bằng các phương pháp như điền bằng giá trị trung bình, giá trị nhỏ nhất, lớn nhất, hoặc số 0. Trong bài tập, ta đã thực hành với dữ liệu về giá nhà và áp dụng các phương pháp này.

Tiếp theo là việc chuẩn hóa dữ liệu. Các đặc trưng có thang đo khác nhau có thể khiến mô hình bị thiên vị. Có ba cách chuẩn hóa phổ biến: Min-Max Scaling đưa giá trị về khoảng [0, 1], Standard Scaling đưa về mean bằng 0 và std bằng 1, và Robust Scaling sử dụng median và IQR thay vì mean và std, phù hợp khi có nhiều outliers.

Với dữ liệu phân loại, ta cần chuyển đổi sang dạng số. Ordinal Encoding gán số thứ tự cho các giá trị có thứ tự, còn One-Hot Encoding tạo các cột nhị phân cho mỗi giá trị phân loại. One-Hot Encoding sẽ làm tăng số chiều dữ liệu nên cần cân nhắc khi có nhiều giá trị phân loại.

Một kỹ thuật khác là binning, chuyển dữ liệu số thành dạng category. Có thể chia đều theo khoảng giá trị, chia theo phần trăm (quantile), hoặc chia theo logic nghiệp vụ cụ thể. Điều này đặc biệt hữu ích với các mô hình Tree.

## 2. Phân tích đơn biến

Phân tích đơn biến là bước đầu tiên trong EDA, giúp hiểu rõ từng biến độc lập trong tập dữ liệu. Trong module này, ta làm việc với bộ dữ liệu Iris nổi tiếng.

Có nhiều loại biểu đồ để phân tích đơn biến. Histogram biểu diễn phân phối của biến số liên tục, giúp nhận biết phân phối chuẩn, lệch, hay đa đỉnh. Box plot hiển thị tóm tắt thống kê như quartiles, median và dễ dàng phát hiện outliers. KDE plot ước tính mật độ phân phối một cách mượt mà. Count plot đếm số lượng mẫu theo từng giá trị, hữu ích cho biến phân loại và kiểm tra sự mất cân bằng dữ liệu. Violin plot kết hợp box plot và KDE plot, cung cấp thông tin chi tiết về phân phối và so sánh giữa các nhóm.

## 3. Phân tích đa biến

Phân tích đa biến khám phá mối quan hệ giữa các biến với nhau và với biến mục tiêu. Trong module này, ta làm việc với bộ dữ liệu Titanic.

Đầu tiên, ta phân tích biến mục tiêu để xác định loại bài toán. Với dữ liệu Titanic, biến mục tiêu là `Survived` (0: chết, 1: sống), đây là bài toán phân loại nhị phân. Ta sử dụng count plot với tham số hue để phân tích các biến phân loại như Pclass, Sex, SibSp, Parch, Embarked và xem chúng ảnh hưởng thế nào đến tỷ lệ sống sót. Từ phân tích, ta thấy class 3 có tỷ lệ chết cao hơn đột biến, nữ có tỷ lệ sống cao hơn nam.

Với biến số liên tục như Age và Fare, ta sử dụng histogram với kde để xem phân phối. Có thể sử dụng binning để dễ quan sát hơn, ví dụ chia Fare thành 3 nhóm: Cheap, Expensive, Luxury. Nhận xét cho thấy mức giá vé cao hơn thì tỷ lệ sống sót tăng mạnh.

Cuối cùng, ta tính correlation matrix để xem mối tương quan giữa các biến. Correlation giúp phát hiện đa cộng tuyến, xác định các đặc trưng tương quan cao với biến mục tiêu, và loại bỏ các đặc trưng dư thừa. Trong bài tập, ta thấy SibSp và Parch có độ tương quan cao nhất (0.38) trong các feature.

## 4. Các mô hình phân lớp và phương pháp đánh giá

Trong module này, ta khám phá nhiều mô hình phân loại khác nhau và cách đánh giá chúng bằng các metrics khác nhau. Sử dụng bộ dữ liệu ung thư vú từ sklearn.

Có nhiều mô hình phân loại phổ biến. Logistic Regression sử dụng hàm sigmoid để dự đoán xác suất, nhanh và dễ giải thích. K-Neighbors Classifier phân loại dựa trên k điểm gần nhất, hiệu quả với dữ liệu không tuyến tính. Decision Tree xây dựng cây quyết định với các nút phân nhánh, dễ hiểu và xử lý được dữ liệu phi tuyến. Support Vector Machine tìm siêu phẳng tối ưu để phân tách các lớp, hiệu quả với dữ liệu nhiều chiều.

Để đánh giá mô hình, ta sử dụng nhiều metrics khác nhau. Accuracy là tỷ lệ dự đoán đúng trên tổng số mẫu, nhưng không phải lúc nào cũng đủ. Precision cho biết trong số các dự đoán dương, có bao nhiêu là đúng, quan trọng khi False Positive đắt đỏ. Recall cho biết trong số các mẫu dương thực tế, mô hình tìm được bao nhiêu, quan trọng khi False Negative đắt đỏ. F1 Score là trung bình điều hòa của Precision và Recall, cân bằng giữa hai chỉ số này. Confusion Matrix là ma trận 2x2 chứa TP, TN, FP, FN, giúp hiểu rõ hơn về khả năng phân loại của mô hình.

## 5. Lựa chọn đặc trưng

Lựa chọn đặc trưng giúp cải thiện hiệu suất mô hình, giảm overfitting và tăng tốc độ huấn luyện. Module này sử dụng bộ dữ liệu breast_cancer với 30 đặc trưng.

Đầu tiên, ta tính correlation matrix để xem mối tương quan giữa các đặc trưng. Correlation giúp phát hiện đa cộng tuyến - khi hai đặc trưng tương quan cao, chúng cung cấp thông tin trùng lặp, làm mô hình không ổn định và khó giải thích.

Ta cũng có thể sử dụng Linear Discriminant Analysis (LDA) để giảm chiều dữ liệu trong bài toán phân loại. LDA tối đa hóa sự phân tách giữa các lớp và tối đa hóa tỷ lệ phương sai giữa các lớp.

Sau đó, ta loại bỏ các đặc trưng có tương quan cao. Viết hàm để tính correlation matrix, sử dụng upper triangle để tránh kiểm tra trùng lặp, và loại bỏ các đặc trưng có correlation vượt quá ngưỡng (ví dụ 0.7). Từ 30 đặc trưng ban đầu, sau khi loại bỏ các đặc trưng tương quan cao, còn lại 11 đặc trưng. Sau khi lựa chọn đặc trưng, ta sử dụng Decision Tree để phân loại và đạt accuracy 86.8%. Lựa chọn đặc trưng hiệu quả giúp cải thiện hiệu suất mô hình, tăng tính giải thích, cải thiện khả năng tổng quát hóa và giảm độ phức tạp.

## 6. Các mô hình hồi quy và phương pháp đánh giá

Module này tập trung vào bài toán hồi quy để dự đoán biến mục tiêu liên tục. Sử dụng dữ liệu USA_Housing.

Có nhiều mô hình hồi quy khác nhau. Linear Regression tìm đường thẳng phù hợp nhất với dữ liệu, đơn giản và dễ giải thích. Decision Tree Regressor chia dữ liệu thành các vùng dựa trên điều kiện, có thể mô hình hóa quan hệ phi tuyến. Support Vector Regression tìm siêu phẳng tối ưu với margin lớn nhất, hiệu quả với dữ liệu nhiều chiều. K-Neighbors Regressor dự đoán dựa trên k điểm gần nhất, đơn giản và không cần giả định về phân phối.

Để đánh giá mô hình hồi quy, ta sử dụng MSE (Mean Squared Error) và MAE (Mean Absolute Error). MSE phạt nặng các lỗi lớn do bình phương, còn MAE dễ hiểu hơn và không phạt nặng outliers. Ta cũng trực quan hóa bằng scatter plot để so sánh dự đoán và thực tế. Với dữ liệu này, Linear Regression cho kết quả tốt nhất trong 4 mô hình.

## 7. Boosting và Ensemble Methods

Module này giới thiệu các phương pháp nâng cao thường được sử dụng trong các cuộc thi Kaggle để đạt độ chính xác cao. Sử dụng dữ liệu ung thư vú.

Có ba mô hình boosting phổ biến. XGBoost tối ưu hóa hiệu suất và tốc độ, xử lý missing values tự động, đạt accuracy khoảng 95.6%. LightGBM nhanh hơn XGBoost và sử dụng ít bộ nhớ hơn, phù hợp với dữ liệu lớn, đạt accuracy khoảng 96.5%. CatBoost xử lý tốt dữ liệu phân loại và ít cần tuning hơn, đạt accuracy khoảng 97.4%. Các mô hình boosting này cho độ chính xác cao hơn đáng kể so với các mô hình cơ bản trước đó.

Ensemble Methods kết hợp kết quả từ nhiều mô hình con để đưa ra dự đoán cuối cùng. Voting Classifier có hai loại: Hard Voting là bỏ phiếu đa số, còn Soft Voting dựa trên xác suất dự đoán và thường tốt hơn. Ta có thể kết hợp 3 mô hình boosting: XGBoost, LightGBM, CatBoost. Lợi ích của Ensemble là giảm variance và bias, cải thiện hiệu suất, và tăng độ ổn định vì kết quả ít phụ thuộc vào dữ liệu training cụ thể.

## 8. Model Selection

Module này giải quyết câu hỏi: "Đối với bài toán cụ thể, ta nên chọn mô hình nào và chọn siêu tham số ra sao?" Sử dụng dữ liệu phân loại sao.

Vấn đề với train-test split đơn giản là phân phối có thể không đồng đều, mô hình có thể overfitting, và kết quả phụ thuộc vào cách chia dữ liệu. Giải pháp là K-Fold Cross Validation: chia dữ liệu thành k phần, mỗi phần lần lượt làm validation set, k-1 phần còn lại làm training set, huấn luyện và đánh giá k lần, rồi lấy trung bình kết quả. Kết quả trực quan hơn và tránh được overfitting.

Trong bài tập, với 100,000 dòng dữ liệu, ta chia thành 10 phần. So sánh các mô hình: Random Forest có F1 cao nhất (khoảng 0.97) nhưng thời gian lâu nhất, Decision Tree có F1 gần bằng Random Forest (khoảng 0.95) nhưng nhanh nhất, KNN có F1 trung bình và thời gian trung bình, Logistic Regression có F1 thấp nhất (khoảng 0.94) nhưng nhanh. Nếu có nhiều thời gian, chọn Random Forest để nâng cao chất lượng. Nếu cần nhanh, chọn Decision Tree với hiệu suất gần tương đương.

Để tối ưu siêu tham số, có ba phương pháp. Validation Curves tìm giá trị tối ưu cho một siêu tham số cụ thể bằng cách thử các giá trị khác nhau và vẽ đồ thị điểm số trên train và validation. Hạn chế là chỉ tối ưu một tham số tại một thời điểm. Grid Search vét cạn tất cả các tổ hợp siêu tham số trong không gian tìm kiếm, đảm bảo tìm được tổ hợp tối ưu nhưng tốn kém về mặt tính toán. Random Search chọn ngẫu nhiên các tổ hợp siêu tham số với số lần thử giới hạn, nhanh hơn Grid Search nhưng không đảm bảo tìm được tối ưu.

Chiến lược tốt là bắt đầu với Validation Curve để tìm giá trị tối ưu cho từng tham số quan trọng, sau đó sử dụng Random Search khi có nhiều tham số và không gian tìm kiếm lớn, cuối cùng sử dụng Grid Search khi không gian tìm kiếm nhỏ và cần độ chính xác cao. Có thể kết hợp: dùng Random Search để thu hẹp không gian, sau đó dùng Grid Search trong vùng tối ưu.

## Tổng kết

Qua 8 module, ta đã học được quy trình hoàn chỉnh của một pipeline Machine Learning: từ tiền xử lý dữ liệu, phân tích dữ liệu, lựa chọn đặc trưng, xây dựng mô hình, đánh giá mô hình, lựa chọn mô hình, tối ưu siêu tham số, đến các kỹ thuật nâng cao như Boosting và Ensemble methods. Mỗi bước đều quan trọng và ảnh hưởng đến kết quả cuối cùng của mô hình.
