#define _CRT_SECURE_NO_WARNINGS
#define LIBRAW_NODLL 1           
#ifdef _MSC_VER
#pragma warning(disable:4251) 
#pragma warning(disable:4819) 
#pragma warning(disable:4244) 
#pragma warning(disable:4267) 
#pragma warning(disable:6387) 
#endif

#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <libraw/libraw.h>
#include <opencv2/opencv.hpp>
#include <map>
#include <queue>
#include <unordered_map>
#include <functional>
#include <string>
#include <algorithm>

using namespace std;
using namespace cv;

// -------------- Constants and structure definitions------------------
// ---------------------- 常量和结构定义 ------------------------------
struct RGBPixel {
    unsigned char r, g, b;
    bool operator<(const RGBPixel& other) const {
        return (r < other.r) || (r == other.r && g < other.g) || (r == other.r && g == other.g && b < other.b);
    }
    bool operator==(const RGBPixel& other) const {
        return r == other.r && g == other.g && b == other.b;
    }
};

// -------------------------- CR2 read 图像读取 --------------------------
vector<RGBPixel> loadCR2Image(const string& filePath, int& width, int& height, int& bitDepth) {
    LibRaw rawProcessor;
    if (rawProcessor.open_file(filePath.c_str()) != LIBRAW_SUCCESS) {
        cerr << "无法打开文件: " << filePath << endl;
        exit(1);
    }
    if (rawProcessor.unpack() != LIBRAW_SUCCESS) {
        cerr << "无法解包 RAW 数据: " << filePath << endl;
        exit(1);
    }


    // 处理RAW数据并生成可见图片
    if (rawProcessor.dcraw_process() != LIBRAW_SUCCESS) {
        std::cerr << "处理RAW数据失败。" << std::endl;

        exit(1);
    }

    // 获取处理后的图像数据
    libraw_processed_image_t* image = rawProcessor.dcraw_make_mem_image();
    if (!image) {
        exit(1);
    }
    width = image->width;
    height = image->height;
    size_t totalPixels = width * height;

    // 创建目标容器
    std::vector<RGBPixel> imageData(totalPixels);
    bitDepth = image->bits;

    for (size_t i = 0; i < totalPixels; ++i) {
        size_t offset = i * 3; // 计算偏移量，假设每像素占用3个字节

        // 假设image->data是连续的BGR数据
        imageData[i].r = image->data[offset];     // R
        imageData[i].g = image->data[offset + 1]; // G
        imageData[i].b = image->data[offset + 2]; // B

        //        // 调试输出
  //        debugFile << "Pixel(" << x << "," << y << "): R="
  //            << (int)imageData[idx].r << " G="
  //            << (int)imageData[idx].g << " B="
  //            << (int)imageData[idx].b << "\n";
    }

    //debugFile.close();

    rawProcessor.recycle();
    return imageData;
}

// ---------------- BitDepth图像位深 (LibRaw 0.21.3) ----------------------
int getBitDepth(const string& filePath) {
    return 8;
    LibRaw rawProcessor;
    if (rawProcessor.open_file(filePath.c_str()) != LIBRAW_SUCCESS) {
        cerr << "无法打开文件: " << filePath << endl;
        exit(1);
    }
}

// ----------------- preprocess：缩放到 [0,255] -------------------------
void preprocessCR2(vector<RGBPixel>& imageData, int width, int height, int bitDepth) {
    double maxVal = pow(2.0, bitDepth) - 1.0;
    for (auto& p : imageData) {
        p.r = static_cast<unsigned char>(std::clamp(
            (int)round((p.r / maxVal) * 255.0), 0, 255));
        p.g = static_cast<unsigned char>(std::clamp(
            (int)round((p.g / maxVal) * 255.0), 0, 255));
        p.b = static_cast<unsigned char>(std::clamp(
            (int)round((p.b / maxVal) * 255.0), 0, 255));
    }
}

// ---------- calculateEntropy (分 R/G/B 分开统计后取平均) -------------
double calculateEntropy(const vector<RGBPixel>& imageData) {
    vector<int> histR(256, 0), histG(256, 0), histB(256, 0);
    for (auto& px : imageData) {
        histR[px.r]++;
        histG[px.g]++;
        histB[px.b]++;
    }
    auto channelEntropy = [&](const vector<int>& hist) {
        double total = (double)imageData.size();
        double ent = 0.0;
        for (int h : hist) {
            if (h > 0) {
                double p = h / total;
                ent -= p * log2(p);
            }
        }
        return ent;
        };
    double eR = channelEntropy(histR);
    double eG = channelEntropy(histG);
    double eB = channelEntropy(histB);
    return (eR + eG + eB) / 3.0;
}

// -------------------------- FD-JND 模型 --------------------------
double calculateFDJND(double luminance, double eccentricity) {
    // 根据文献
    double minJND = 1.0;
    double maxJND = 20.0;
    double jnd = 2.0 * luminance / 7.0 + 4.0 * eccentricity / 7.0;
    return std::clamp(jnd, minJND, maxJND);
}

// --------------- Floyd-Steinberg误差扩散 + JND量化 -------------------
void quantizeImageWithFDJND(vector<RGBPixel>& imageData, int width, int height) {
    // 小函数，用于扩散误差到相邻像素
    auto spreadError = [&](int idx, double errR, double errG, double errB, double ratio) {
        if (idx < 0 || idx >= (int)imageData.size()) return;
        double newR = imageData[idx].r + errR * ratio;
        double newG = imageData[idx].g + errG * ratio;
        double newB = imageData[idx].b + errB * ratio;
        // clamp
        imageData[idx].r = (unsigned char)std::clamp((int)round(newR), 0, 255);
        imageData[idx].g = (unsigned char)std::clamp((int)round(newG), 0, 255);
        imageData[idx].b = (unsigned char)std::clamp((int)round(newB), 0, 255);
        };

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            double R = imageData[idx].r;
            double G = imageData[idx].g;
            double B = imageData[idx].b;

            // 计算亮度 + 偏心角 + FD-JND
            double luminance = 0.3 * R + 0.59 * G + 0.11 * B;
            double e = sqrt(pow(x - width / 2.0, 2) + pow(y - height / 2.0, 2));
            double jnd = calculateFDJND(luminance, e);

            // 量化
            double qR = round(R / jnd) * jnd;
            double qG = round(G / jnd) * jnd;
            double qB = round(B / jnd) * jnd;

            // clamp
            qR = std::clamp(qR, 0.0, 255.0);
            qG = std::clamp(qG, 0.0, 255.0);
            qB = std::clamp(qB, 0.0, 255.0);

            imageData[idx].r = (unsigned char)(qR);
            imageData[idx].g = (unsigned char)(qG);
            imageData[idx].b = (unsigned char)(qB);

            // 误差
            double errR = R - qR;
            double errG = G - qG;
            double errB = B - qB;

            // Floyd-Steinberg 扩散
            if (x + 1 < width) {
                spreadError(idx + 1, errR, errG, errB, 7.0 / 16.0);
            }
            if (y + 1 < height) {
                if (x > 0) {
                    spreadError(idx + width - 1, errR, errG, errB, 3.0 / 16.0);
                }
                spreadError(idx + width, errR, errG, errB, 5.0 / 16.0);
                if (x + 1 < width) {
                    spreadError(idx + width + 1, errR, errG, errB, 1.0 / 16.0);
                }
            }
        }
    }
}

// -------------------------- calculateMSE/PSNR --------------------------

//double calculatePSNR(const vector<RGBPixel>& orig, const vector<RGBPixel>& proc, int width, int height) {
   // if (orig.size() != proc.size()) return 0.0;
   // double mse = 0.0;
   // int total = width * height;
    //for (int i = 0; i < total; ++i) {
      //  double dr = (double)orig[i].r - (double)proc[i].r;
     //   double dg = (double)orig[i].g - (double)proc[i].g;
      //  double db = (double)orig[i].b - (double)proc[i].b;
      //  mse += (dr * dr + dg * dg + db * db);
    //}
    //mse /= (3.0 * total);
    //if (mse < 1e-12) return 999.99;
    //double maxVal = 255.0;
   // return 10.0 * log10((maxVal * maxVal) / mse);
//}
double calculatePSNR(const vector<RGBPixel>& orig, const vector<RGBPixel>& proc, int width, int height, double& outMSE) {
    if (orig.size() != proc.size()) {
        outMSE = 0.0;
        return 0.0;
    }
    double mse = 0.0;
    int total = width * height;
    for (int i = 0; i < total; ++i) {
        double dr = (double)orig[i].r - (double)proc[i].r;
        double dg = (double)orig[i].g - (double)proc[i].g;
        double db = (double)orig[i].b - (double)proc[i].b;
        mse += (dr * dr + dg * dg + db * db);
    }
    mse /= (3.0 * total);
    outMSE = mse;  

    if (mse < 1e-12) return 999.99;

    double maxVal = 255.0;
    return 10.0 * log10((maxVal * maxVal) / mse);
}


// -------------------------- RLE 压缩/解压 --------------------------
vector<pair<unsigned short, int>> rleCompress(const vector<unsigned short>& data) {
    vector<pair<unsigned short, int>> rle;
    if (data.empty()) return rle;

    unsigned short prev = data[0];
    int count = 1;
    for (size_t i = 1; i < data.size(); ++i) {
        if (data[i] == prev) {
            count++;
        }
        else {
            rle.emplace_back(prev, count);
            prev = data[i];
            count = 1;
        }
    }
    rle.emplace_back(prev, count);
    return rle;
}

vector<unsigned short> rleDecompress(const vector<pair<unsigned short, int>>& rle) {
    vector<unsigned short> decompressed;
    for (const auto& entry : rle) {
        unsigned short value = entry.first;
        int run = entry.second;
        decompressed.insert(decompressed.end(), run, value);
    }
    return decompressed;
}
// --------------------------  Huffman压缩/解压 --------------------------
// 哈夫曼树节点
struct HuffmanNode {
    RGBPixel pixel;
    int frequency = 0;
    HuffmanNode* left;
    HuffmanNode* right;

    static size_t next_id; // 静态变量用于分配唯一ID
    size_t id;
    HuffmanNode(RGBPixel p, int freq) : pixel(p), frequency(freq), left(nullptr), right(nullptr), id(next_id++) {}
    HuffmanNode(HuffmanNode* left, HuffmanNode* right) : pixel(left->pixel), frequency(left->frequency + right->frequency), left(left), right(right), id(next_id++) {}

    bool operator>(const HuffmanNode& other) const {
        if (frequency == other.frequency)
            return id > other.id;
        return frequency > other.frequency;
    }
    bool operator<(const HuffmanNode& other) const {
        if (frequency == other.frequency)
            return id < other.id;
        return frequency < other.frequency;
    }
};
size_t HuffmanNode::next_id = 0; // 初始化静态成员

struct CompareHuff {
    bool operator()(HuffmanNode* a, HuffmanNode* b) {
        return a->frequency > b->frequency;
    }
};

// 用于生成哈夫曼编码的递归函数
void generateHuffmanCodes(HuffmanNode* root, const std::string& code, std::map<RGBPixel, std::string>& huffmanCodes) {
    if (!root) return;
    if (!root->left && !root->right) {
        huffmanCodes[root->pixel] = code;
        //std::cout <<"root req: "<<root->frequency<<" code: " << code << std::endl;
        return;
    }
    if (root->left)
        generateHuffmanCodes(root->left, code + "0", huffmanCodes);
    if (root->right)
        generateHuffmanCodes(root->right, code + "1", huffmanCodes);
}
// 遍历哈夫曼树并打印所有节点的数据
void printHuffmanTree(HuffmanNode* node) {
    if (node == nullptr) return;

    // 打印当前节点的数据
    std::cout << "id: " << node->id << " Pixel (r: " << (int)node->pixel.r
        << ", g: " << (int)node->pixel.g
        << ", b: " << (int)node->pixel.b
        << ") - Frequency: " << node->frequency << std::endl;

    // 递归遍历左子树
    printHuffmanTree(node->left);

    // 递归遍历右子树
    printHuffmanTree(node->right);
}
// 比较函数，用于按频率排序
bool compareByFrequency(const std::pair<RGBPixel, int>& a, const std::pair<RGBPixel, int>& b) {
    return a.second >= b.second; // 按频率升序排序
}
// 对图像进行哈夫曼编码
void huffmanCompress(const std::vector<RGBPixel>& image, std::map<RGBPixel, std::string>& huffmanCodes, std::vector<bool>& compressedData) {
    // 1. 统计每个颜色的频率
    std::map<RGBPixel, int> frequencyMap;
    for (const auto& pixel : image) {
        frequencyMap[pixel]++;
    }

    // 2. 构建哈夫曼树
    std::priority_queue<HuffmanNode*, std::vector<HuffmanNode*>, CompareHuff> minHeap;

    for (const auto& pair : frequencyMap) {
        minHeap.push(new HuffmanNode(pair.first, pair.second));
        //std::cout<<"pixel: "<<(int)pair.first.r<<" "<<(int)pair.first.g<<" "<<(int)pair.first.b<<" "<<pair.second<<std::endl;
    }
    while (minHeap.size() > 1) {
        HuffmanNode* left = minHeap.top(); minHeap.pop();
        HuffmanNode* right = minHeap.top(); minHeap.pop();
        HuffmanNode* parent = new HuffmanNode(RGBPixel{ 0,0,0 }, left->frequency + right->frequency);
        parent->left = left;
        parent->right = right;
        minHeap.push(parent);
        //minHeap.push(new HuffmanNode(left, right));
    }

    HuffmanNode* root = minHeap.top();
    //printHuffmanTree(root);
    // 3. 生成哈夫曼编码表
    generateHuffmanCodes(root, "", huffmanCodes);
    // 4. 使用哈夫曼编码压缩图像数据
    std::string tmp;
    for (const auto& pixel : image) {
        std::string code = huffmanCodes[pixel];
        tmp += code;
        for (char c : code) {
            compressedData.push_back(c == '1');
        }
    }
}
// 序列化哈夫曼编码表到文件
void saveHuffmanCodesToFile(const std::map<RGBPixel, std::string>& huffmanCodes, const std::vector<bool>& compressedData, const std::string& filename) {
    std::ofstream outFile(filename, std::ios::binary);

    // 保存哈夫曼编码表的大小
    size_t tableSize = huffmanCodes.size();
    outFile.write(reinterpret_cast<const char*>(&tableSize), sizeof(tableSize));

    // 序列化哈夫曼编码表
    for (const auto& entry : huffmanCodes) {
        // 写入 RGB 值
        outFile.write(reinterpret_cast<const char*>(&entry.first), sizeof(RGBPixel));

        // 写入编码字符串长度
        size_t codeLength = entry.second.size();
        outFile.write(reinterpret_cast<const char*>(&codeLength), sizeof(codeLength));

        // 写入编码字符串
        outFile.write(entry.second.c_str(), codeLength);
    }

    // 保存压缩数据的位数
    size_t numBits = compressedData.size();
    outFile.write(reinterpret_cast<const char*>(&numBits), sizeof(size_t));

    // 写入压缩数据
    unsigned char byte = 0;
    int bitCount = 0;
    for (bool bit : compressedData) {
        byte = (byte << 1) | static_cast<unsigned char>(bit);
        bitCount++;
        if (bitCount == 8) {
            outFile.write(reinterpret_cast<const char*>(&byte), sizeof(unsigned char));
            byte = 0;
            bitCount = 0;
        }
    }

    // 写入最后不足 8 位的字节
    if (bitCount > 0) {
        byte <<= (8 - bitCount);
        outFile.write(reinterpret_cast<const char*>(&byte), sizeof(unsigned char));
    }

    outFile.close();

}

// 将压缩后的数据保存到二进制文件
void saveCompressedData(const std::vector<bool>& compressedData, const std::string& filename) {
    std::ofstream outFile(filename, std::ios::binary);
    size_t numBits = compressedData.size();

    // 写入位数信息
    outFile.write(reinterpret_cast<const char*>(&numBits), sizeof(size_t));

    // 写入压缩数据
    unsigned char byte = 0;
    int bitCount = 0;
    for (bool bit : compressedData) {
        byte = (byte << 1) | static_cast<unsigned char>(bit);
        bitCount++;
        if (bitCount == 8) {
            outFile.write(reinterpret_cast<const char*>(&byte), sizeof(unsigned char));
            byte = 0;
            bitCount = 0;
        }
    }
    // 写入最后不足 8 位的字节
    if (bitCount > 0) {
        byte <<= (8 - bitCount);
        outFile.write(reinterpret_cast<const char*>(&byte), sizeof(unsigned char));
    }
    outFile.close();
}
void saveHuffmanData(const std::map<RGBPixel, std::string>& huffmanCodes,
    const std::vector<bool>& compressedData,
    const std::string& filename) {
    //std::ofstream outFile(filename, std::ios::binary);

    // 保存哈夫曼编码表
    saveHuffmanCodesToFile(huffmanCodes, compressedData, filename);

    // 保存压缩数据
    //saveCompressedData(compressedData, filename);

    //outFile.close();
}

// 读取哈夫曼编码表
std::vector<bool> loadHuffmanCodesFromFile(const std::string& filename,
    std::map<RGBPixel, std::string>& huffmanCodes) {
    std::ifstream inFile(filename, std::ios::binary);

    // 读取哈夫曼表的大小
    size_t tableSize;
    inFile.read(reinterpret_cast<char*>(&tableSize), sizeof(tableSize));

    // 读取哈夫曼编码表
    for (size_t i = 0; i < tableSize; ++i) {
        RGBPixel pixel;
        inFile.read(reinterpret_cast<char*>(&pixel), sizeof(RGBPixel));

        size_t codeLength;
        inFile.read(reinterpret_cast<char*>(&codeLength), sizeof(codeLength));

        std::string code(codeLength, '\0');
        inFile.read(&code[0], codeLength);

        huffmanCodes[pixel] = code;
    }

    // 读取压缩数据的位数
    size_t numBits;
    inFile.read(reinterpret_cast<char*>(&numBits), sizeof(size_t));
    std::cout << "numbits :" << numBits << std::endl;
    // 读取压缩数据
    std::vector<bool> compressedData;
    unsigned char byte;
    int bitCount = 0;
    for (size_t i = 0; i < numBits; ++i) {
        if (bitCount == 0) {
            inFile.read(reinterpret_cast<char*>(&byte), sizeof(unsigned char));  // 读取一个字节
        }

        compressedData.push_back((byte >> (7 - bitCount)) & 1);  // 按位读取
        bitCount++;

        if (bitCount == 8) {
            bitCount = 0;  // 重置 bitCount
        }
    }

    inFile.close();
    return compressedData;

    //inFile.close();
}
// 读取压缩数据
std::vector<bool> loadCompressedData(const std::string& filename) {
    std::ifstream inFile(filename, std::ios::binary);
    size_t numBits;
    inFile.read(reinterpret_cast<char*>(&numBits), sizeof(size_t));
    std::cout << "load bit num " << numBits << std::endl;
    std::vector<bool> compressedData;
    unsigned char byte;
    int bitCount = 0;
    for (size_t i = 0; i < numBits; ++i) {
        if (bitCount == 0) {
            inFile.read(reinterpret_cast<char*>(&byte), sizeof(unsigned char));  // 读取一个字节
        }

        // 按位读取每个字节
        compressedData.push_back((byte >> (7 - bitCount)) & 1);  // 从字节中提取位
        bitCount++;

        if (bitCount == 8) {
            bitCount = 0;  // 重置 bitCount
        }
    }

    inFile.close();
    return compressedData;
}

// 解码哈夫曼编码数据
std::vector<RGBPixel> huffmanDecompress(const std::vector<bool>& compressedData,
    const std::map<std::string, RGBPixel>& reverseHuffmanCodes) {
    std::vector<RGBPixel> decompressedImage;
    std::string currentCode;
    for (bool bit : compressedData) {
        currentCode += (bit ? "1" : "0");
        if (reverseHuffmanCodes.find(currentCode) != reverseHuffmanCodes.end()) {
            decompressedImage.push_back(reverseHuffmanCodes.at(currentCode));
            currentCode.clear();
        }
    }
    return decompressedImage;
}


cv::Mat convertToCvMat(const std::vector<RGBPixel>& imageData, int width, int height)
{
    cv::Mat mat(height, width, CV_8UC3);
    unsigned char* p = mat.ptr<unsigned char>();

    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            size_t idx = y * width + x;
            p[idx * 3 + 0] = imageData[idx].b;
            p[idx * 3 + 1] = imageData[idx].g;
            p[idx * 3 + 2] = imageData[idx].r;
        }
    }
    return mat;
}
// ---------------------- processImage主处理流程 ------------------------
void processImage(const string& inputFilePath,
    const string& outputCompressedFilePath,
    int compressionChoice) {
    // 1) 读图
    int width = 0, height = 0, bitDepth = 0;
    vector<RGBPixel> imageData = loadCR2Image(inputFilePath, width, height, bitDepth);

    // 保存原始图像数据
    vector<RGBPixel> originalImage = imageData;
    cv::Mat mat0 = convertToCvMat(imageData, width, height);
    cv::imwrite("output0.jpg", mat0);
    // 2) 获取位深
    cout << "bitDepth图像位深: " << bitDepth << " bit" << endl;

    // 3) 预处理
    preprocessCR2(imageData, width, height, bitDepth);

    // 4) 量化前熵
    double eBefore = calculateEntropy(imageData);
    cout << "EbeforeQ量化前图像熵: " << eBefore << endl;

    // 5) FD-JND量化 & Floyd-Steinberg
    quantizeImageWithFDJND(imageData, width, height);
    cv::Mat mat1 = convertToCvMat(imageData, width, height);
    cv::imwrite("output1.jpg", mat1);

    // 6) 量化后熵
    double eAfter = calculateEntropy(imageData);
    cout << "EafterQ量化后图像熵: " << eAfter << endl;

    // ================ 压缩二选一 ================
    if (compressionChoice == 1) {
        // 使用 RLE 压缩
        vector<unsigned short> flatRedChannel, flatGreenChannel, flatBlueChannel; // 分别保存RGB三通道
        for (const auto& px : imageData) {
            flatRedChannel.push_back(px.r);
            flatGreenChannel.push_back(px.g);
            flatBlueChannel.push_back(px.b);
        }

        // 对每个通道分别进行RLE压缩
        auto compressedRed = rleCompress(flatRedChannel);
        auto compressedGreen = rleCompress(flatGreenChannel);
        auto compressedBlue = rleCompress(flatBlueChannel);

        // 计算原始数据大小
        size_t originalSize = width * height * (bitDepth / 8) * 3; // 原始数据大小

        // 计算 RLE 压缩后的总大小
        size_t compressedSize = compressedRed.size() + compressedGreen.size() + compressedBlue.size();

        // 计算压缩比例
        double compressionRatio = (double)compressedSize / originalSize;
        cout << "RLE压缩完成。相对于原始数据的压缩比例rate: " << compressionRatio << endl;

        //cout << "RLE压缩完成。rate压缩比: "
          //  << (double)(compressedRed.size() + compressedGreen.size() + compressedBlue.size()) /
           // (flatRedChannel.size() + flatGreenChannel.size() + flatBlueChannel.size())
            //<< endl;

        // 分别解压
        auto decompressedRed = rleDecompress(compressedRed);
        auto decompressedGreen = rleDecompress(compressedGreen);
        auto decompressedBlue = rleDecompress(compressedBlue);

        // 检查解压后的数据是否一致
        if (decompressedRed.size() != flatRedChannel.size() ||
            decompressedGreen.size() != flatGreenChannel.size() ||
            decompressedBlue.size() != flatBlueChannel.size()) {
            cerr << "RLE解压后数据大小不符!" << endl;
            return;
        }

        // 还原图像
        vector<RGBPixel> restoredImage(decompressedRed.size());
        for (size_t i = 0; i < decompressedRed.size(); ++i) {
            restoredImage[i] = {
                static_cast<unsigned char>(std::clamp(static_cast<int>(decompressedRed[i]), 0, 255)),
                static_cast<unsigned char>(std::clamp(static_cast<int>(decompressedGreen[i]), 0, 255)),
                static_cast<unsigned char>(std::clamp(static_cast<int>(decompressedBlue[i]), 0, 255))
            };
        }

        cv::Mat mat = convertToCvMat(restoredImage, width, height);
        cv::imwrite("output2_rle.jpg", mat);

        double mse = 0.0;
        double psnr = calculatePSNR(originalImage, restoredImage, width, height, mse);
        cout << "MSE: " << mse << ", PSNR: " << psnr << " dB" << endl;

    }
    else if (compressionChoice == 2) {
        // 使用huffman霍夫曼压缩

        std::map<RGBPixel, std::string> huffmanCodes1;
        std::vector<bool> compressedData;
      
        // 压缩图像
        huffmanCompress(imageData, huffmanCodes1, compressedData);

        // 保存压缩数据
        saveHuffmanData(huffmanCodes1, compressedData, outputCompressedFilePath);
        cout << "霍夫曼压缩完成, 已保存: " << outputCompressedFilePath << endl;

        // 读取哈夫曼编码表和压缩数据
        std::map<RGBPixel, std::string> huffmanCodes;
        std::vector<bool> compressedData1 = loadHuffmanCodesFromFile(outputCompressedFilePath, huffmanCodes);

        //std::cout << "加载完成，路径"  << std::endl;
        // 创建反向哈夫曼编码表
        std::map<std::string, RGBPixel> reverseHuffmanCodes;
        for (const auto& entry : huffmanCodes) {
            reverseHuffmanCodes[entry.second] = entry.first;
        }

        // 读取压缩数据
        //std::vector<bool> compressedData1 = loadCompressedData(outputCompressedFilePath);
        //std::cout <<"  加载的大小 " << compressedData1.size() << std::endl;
        // 解压图像数据
        //std::cout << "解压图像数据" << std::endl;
        std::vector<RGBPixel> decompressedImage = huffmanDecompress(compressedData1, reverseHuffmanCodes);
        cv::Mat mat = convertToCvMat(decompressedImage, width, height);
        cv::imwrite("output2_huffman.jpg", mat);

        double mse = 0.0;
        double psnr = calculatePSNR(originalImage, decompressedImage, width, height, mse);
        cout << "MSE: " << mse << ", PSNR: " << psnr << " dB" << endl;
    }
    else {
        cerr << "无效的压缩选项!" << endl;
    }
}


// -------------------------- main --------------------------
int main() {
    // imageFilePath图像文件路径
    string inputFilePath = "D:\\dataTransimission\\finalproject\\RAWCANON1.CR2";
    string outputCompressedFilePath = "D:\\dataTransimission\\finalproject\\compressed_data.bin";

    cout << "请选择压缩算法:\n1. RLE\n2. Huffman\n输入(1/2): ";
    int choice;
    cin >> choice;

    //// 执行
    processImage(inputFilePath, outputCompressedFilePath, choice);

    return 0;
}