#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <numbers>
#include <Eigen/Dense>
#include <fstream>
#include <nlohmann/json.hpp>
#include <variant>
#include <opencv4/opencv2/opencv.hpp>
#include <random>


struct image_data { // This struct represents the image data.
	int num_images;
	int height;
	int width;
	std::vector<Eigen::VectorXd> images;
};
struct label_data { // This struct represents the label data.
	int num_labels;
	std::string type;
	std::vector<std::string> label_classes; // This is a vector of classes, e.g. [0,1,2,3,4,5,6,7,8,9] for MNIST.
	std::vector<int> labels;
};

image_data input_image_data(std::string file_path) {
	std::ifstream file(file_path, std::ios::binary);

	image_data data;
	uint32_t header_len;

	file.read(reinterpret_cast<char*>(&header_len), sizeof(uint32_t));
	std::string dictionary(header_len, '\0');
	file.read(dictionary.data(), header_len);

	nlohmann::json header_dict = nlohmann::json::parse(dictionary);
	std::vector<int> shape = header_dict["shape"];

	std::cout << "Header gelesen: " << shape[0] << " Bilder, " << shape[1] << "x" << shape[2] << std::endl;

	std::vector<Eigen::VectorXd> images(shape[0]);

	for (int i = 0; i < shape[0]; ++i) {
		int pixel_count = shape[1] * shape[2];

		// 1. Temporärer float-Puffer
		std::vector<float> temp(pixel_count);
		file.read(reinterpret_cast<char*>(temp.data()), pixel_count * sizeof(float));

		// 2. Kopiere mit Konvertierung nach double
		images[i] = Eigen::VectorXd(pixel_count);
		for (int j = 0; j < pixel_count; ++j) {
			images[i][j] = static_cast<double>(temp[j]);
		}
	}
	file.close();
	data = { shape[0], shape[1], shape[2], images };
	return data;
}

label_data input_label_data(std::string file_path) {
	std::ifstream file(file_path, std::ios::binary);

	label_data data;
	uint32_t header_len;

	file.read(reinterpret_cast<char*>(&header_len), sizeof(uint32_t));
	std::string dictionary(header_len, '\0');
	file.read(dictionary.data(), header_len);

	nlohmann::json header_dict = nlohmann::json::parse(dictionary);
	std::string label_type = header_dict["type"];
	std::vector<std::string> label_classes = header_dict["classes"];
	std::vector<int> shape = header_dict["shape"];

	std::cout << "Header gelesen: " << shape[0] << " Bilder, " << std::endl;

	std::vector<int> labels(shape[0]);
	file.read(reinterpret_cast<char*>(labels.data()), shape[0] * sizeof(int));

	file.close();
	data = { shape[0], label_type, label_classes, labels};
	return data;
}
void display_image(const std::vector<float>& image, const int label,int height, int width) {
	cv::Mat matrix(height, width, CV_32F);
	for (int i = 0; i < height; i++) { // Resize the first image to 28x28 for display purposes
		for (int j = 0; j < width; j++) {
			matrix.at<float>(i, j) = image[j + i * width];
		}
	}
	cv::namedWindow(std::to_string(label), cv::WINDOW_NORMAL);
	cv::imshow(std::to_string(label), matrix);
	cv::waitKey(0); // Wait for a key press to close the window
}

std::unordered_map<std::string, Eigen::VectorXd> onehot_label_mapping(std::vector<std::string>& labels) {
	std::set<std::string> unique_labels(labels.begin(), labels.end()); // Get unique labels
	std::unordered_map<std::string, Eigen::VectorXd> label_map;
	int class_index = 0;
	for (const std::string& label : unique_labels) {
		Eigen::VectorXd onehot_vector = Eigen::VectorXd::Zero(unique_labels.size());
		onehot_vector(class_index++) = 1.0; // Set the current class index to 1
		label_map[label] = onehot_vector; // Map the label to its one-hot vector
	}
	return label_map;
};

std::vector<float> convert_Eigen_VectorXd_to_float_std_vector(const Eigen::VectorXd & vec) {
	std::vector<float> result(vec.size());
	std::transform(vec.data(), vec.data() + vec.size(), result.begin(),
		[](double val) { return static_cast<float>(val); });
	return result;
}



int main() {

	image_data x_train_image_data = input_image_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\x_train.bin)");
	label_data y_train_label_data = input_label_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\y_train.bin)");
	image_data x_val_image_data = input_image_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\x_val.bin)");
	label_data y_val_label_data = input_label_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\y_val.bin)");
	std::cout << "Bilder gelesen." << std::endl;
	std::cout << "Erstes Trainings-Bild: " << x_train_image_data.images[0][28*28-1] << " Werte" << std::endl;
	std::cout << "Erstes Validierungs-Bild: " << x_val_image_data.images[0][28 * 28 - 1] << " Werte" << std::endl;
	std::cout << "Maximum: " << *std::max_element(x_train_image_data.images[0].begin(), x_train_image_data.images[0].end()) << std::endl;

	for (int i = 0; i < y_train_label_data.label_classes.size(); i++) {
		std::cout << y_train_label_data.label_classes[i] << std::endl;
	}
	
	std::cout << "Label " << y_train_label_data.labels[20] << std::endl;
	std::vector<float> temp_image = convert_Eigen_VectorXd_to_float_std_vector(x_train_image_data.images[7]);
	display_image(temp_image, y_train_label_data.labels[7], x_train_image_data.height, x_train_image_data.width);
	temp_image = convert_Eigen_VectorXd_to_float_std_vector(x_val_image_data.images[7]);
	display_image(temp_image, y_val_label_data.labels[7], x_val_image_data.height, x_val_image_data.width);

	std::mt19937 rng(59); // Initialisiere den Zufallszahlengenerator mit einem festen Seed
	std::vector<size_t> indices(x_train_image_data.num_images);
	std::iota(indices.begin(), indices.end(), 0); // Fülle mit 0,1,2,...,N-1
	std::shuffle(indices.begin(), indices.end(), rng);
	temp_image = convert_Eigen_VectorXd_to_float_std_vector(x_train_image_data.images[7]);
	display_image(temp_image, y_train_label_data.labels[7], x_train_image_data.height, x_train_image_data.width);
	std::cout << "Label " << y_train_label_data.labels[20] << std::endl;

	std::shuffle(indices.begin(), indices.end(), rng);
	temp_image = convert_Eigen_VectorXd_to_float_std_vector(x_train_image_data.images[7]);
	display_image(temp_image, y_train_label_data.labels[7], x_train_image_data.height, x_train_image_data.width);
	std::cout << "Label " << y_train_label_data.labels[20] << std::endl;
	std::unordered_map<std::string, Eigen::VectorXd> onehot_map = onehot_label_mapping(y_train_label_data.label_classes);
	std::cout << "One-hot encoding for label '0': " << onehot_map["0"].transpose() << std::endl;

	std::vector<Eigen::VectorXd> y_train_label_data_classification;
	for (int i = 0; i < y_train_label_data.num_labels; i++) {
		y_train_label_data_classification.push_back(onehot_map[y_train_label_data.label_classes[y_train_label_data.labels[i]]]);
	}

	std::vector<Eigen::VectorXd> y_val_label_data_classification;
	for (int i = 0; i < y_val_label_data.num_labels; i++) {
		y_val_label_data_classification.push_back(onehot_map[y_val_label_data.label_classes[y_val_label_data.labels[i]]]);
	}

	std::cout << "One-hot encoding for label at '0': " << y_train_label_data_classification[0].transpose() << std::endl;
	std::cout << "One-hot encoding for label at the end: " << y_val_label_data_classification[y_val_label_data.num_labels-1].transpose() << std::endl;

	return 0;
}