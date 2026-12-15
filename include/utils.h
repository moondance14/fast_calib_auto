#ifndef _UTILS_H_
#define _UTILS_H_

#include <rclcpp/rclcpp.hpp>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <opencv2/opencv.hpp>
#include <vector>


#define DEBUG               1
#define TARGET_NUM_CIRCLES  4
#define GEOMETRY_TOLERANCE  0.06
#define MAX_FRAMES          120


struct SampleResult
{
    int idx;
    pcl::PointCloud<pcl::PointXYZ>::Ptr lidar_centers;
    pcl::PointCloud<pcl::PointXYZ>::Ptr qr_centers;
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
    cv::Mat img;
    bool ok;
};

struct SampleParams {
    std::string image_path;
    std::string bag_path;
    std::string lidar_topic;
    std::string image_topic;
    double      y_min, y_max;
    double      intensity_threshold;
};


struct Params
{
    double                      fx;
    double                      fy;
    double                      cx;
    double                      cy;
    double                      k1;
    double                      k2;
    double                      p1;
    double                      p2;
    double                      delta_width_qr_center;
    double                      delta_height_qr_center;
    double                      delta_width_circles;
    double                      delta_height_circles;
    double                      marker_size;
    double                      circle_radius;
    double                      x_min;
    double                      x_max;
    double                      z_min;
    double                      z_max;
    int                         min_detected_markers;
    int                         x_sign;//1-left;-1-right
    std::string                 output_path;
    std::vector<SampleParams>   samples;
};


Params loadParameters(std::shared_ptr<rclcpp::Node> node)
{
    Params params;
    //camera
    node->declare_parameter("fx",                      1215.31801774424);
    node->declare_parameter("fy",                      1214.72961288138);
    node->declare_parameter("cx",                      1047.86571859677);
    node->declare_parameter("cy",                      745.068353101898);
    node->declare_parameter("k1",                      -0.33574781188503);
    node->declare_parameter("k2",                      0.10996870793601);
    node->declare_parameter("p1",                      0.000157303079833973);
    node->declare_parameter("p2",                      0.000544930726278493);
    node->get_parameter("fx",                          params.fx);
    node->get_parameter("fy",                          params.fy);
    node->get_parameter("cx",                          params.cx);
    node->get_parameter("cy",                          params.cy);
    node->get_parameter("k1",                          params.k1);
    node->get_parameter("k2",                          params.k2);
    node->get_parameter("p1",                          params.p1);
    node->get_parameter("p2",                          params.p2);
    //board
    node->declare_parameter("marker_size",             0.16);
    node->declare_parameter("delta_width_qr_center",   0.55);
    node->declare_parameter("delta_height_qr_center",  0.35);
    node->declare_parameter("delta_width_circles",     0.5);
    node->declare_parameter("delta_height_circles",    0.4);
    node->declare_parameter("circle_radius",           0.12);
    node->declare_parameter("min_detected_markers",    3);
    node->get_parameter("marker_size",                 params.marker_size);
    node->get_parameter("delta_width_qr_center",       params.delta_width_qr_center);
    node->get_parameter("delta_height_qr_center",      params.delta_height_qr_center);
    node->get_parameter("delta_width_circles",         params.delta_width_circles);
    node->get_parameter("delta_height_circles",        params.delta_height_circles);
    node->get_parameter("circle_radius",               params.circle_radius);
    node->get_parameter("min_detected_markers",        params.min_detected_markers);
    //output
    node->declare_parameter("output_path",             std::string("/tmp/fast_calib_output"));
    node->get_parameter("output_path",                 params.output_path);
    //input
    std::vector<std::string> image_paths, bag_paths, lidar_topics, image_topics;
    node->declare_parameter("image_paths",             std::vector<std::string>{});
    node->declare_parameter("bag_paths",               std::vector<std::string>{});
    node->declare_parameter("lidar_topics",            std::vector<std::string>{});
    node->declare_parameter("image_topics",            std::vector<std::string>{});
    node->get_parameter("image_paths",                 image_paths);
    node->get_parameter("bag_paths",                   bag_paths);
    node->get_parameter("lidar_topics",                lidar_topics);
    node->get_parameter("image_topics",                image_topics);
    //global filter x,z
    node->declare_parameter("x_min",                   -6.5);
    node->declare_parameter("x_max",                   6.5);
    node->declare_parameter("z_min",                   -1.5);
    node->declare_parameter("z_max",                   1.5);
    node->get_parameter("x_min",                       params.x_min);
    node->get_parameter("x_max",                       params.x_max);
    node->get_parameter("z_min",                       params.z_min);
    node->get_parameter("z_max",                       params.z_max);
    //filter
    std::vector<double> dist_mins, dist_maxs, intensity_mins;
    node->declare_parameter("dist_mins",               std::vector<double>{});
    node->declare_parameter("dist_maxs",               std::vector<double>{});
    node->declare_parameter("intensity_mins",          std::vector<double>{});
    node->get_parameter("dist_mins",                   dist_mins);
    node->get_parameter("dist_maxs",                   dist_maxs);
    node->get_parameter("intensity_mins",              intensity_mins);
    node->declare_parameter("x_sign",                  1);
    node->get_parameter("x_sign",                      params.x_sign);

    //size_t n = image_paths.size();
    size_t n = bag_paths.size();
    if (n == 0)
    {
        //RCLCPP_ERROR(node->get_logger(), "[Params]image_paths is empty,please check config file...");
        RCLCPP_ERROR(node->get_logger(), "[Params]bag_paths is empty,please check config file...");
        return params;
    }
    auto check = [&](size_t sz, const char* name)
    {
        if (sz != n)
        RCLCPP_ERROR(node->get_logger(), "[Params] %s number:(%zu) not matched with image_paths:(%zu)", name, sz, n);
    };
    //check(bag_paths.size(),     "bag_paths");
    check(lidar_topics.size(),  "lidar_topics");
    check(image_topics.size(),  "image_topics");
    check(dist_mins.size(),     "dist_mins");
    check(dist_maxs.size(),     "dist_maxs");
    check(intensity_mins.size(),"intensity_mins");

    for (size_t i = 0; i < n; i++)
    {
        SampleParams sp;
        if(!image_paths.empty())
            sp.image_path           = image_paths[i];
        sp.bag_path             = bag_paths[i];
        sp.lidar_topic          = lidar_topics[i];
        sp.image_topic          = image_topics[i];
        sp.y_min                = dist_mins[i];
        sp.y_max                = dist_maxs[i];
        sp.intensity_threshold  = intensity_mins[i];
        params.samples.push_back(sp);
    }

    return params;
}


void sortCenters(const pcl::PointCloud<pcl::PointXYZ>::Ptr& input, pcl::PointCloud<pcl::PointXYZ>::Ptr& output, const Eigen::Vector3f& world_up, int x_sign = 0)
{
    if (input->size() != 4)
    {
        std::cerr << "[sortCenters] Need exactly 4 points, got " << input->size() << std::endl;
        return;
    }
    Eigen::Vector3f centroid(0, 0, 0);
    for (const auto& p : *input)
        centroid += Eigen::Vector3f(p.x, p.y, p.z);
    centroid /= 4.0f;
    int   up_axis = 0;
    float max_abs = 0.0f;
    for (int i = 0; i < 3; ++i)
    {
        if (std::fabs(world_up[i]) > max_abs)
        {
            max_abs  = std::fabs(world_up[i]);
            up_axis  = i;
        }
    }
    bool up_is_positive = (world_up[up_axis] > 0.0f);
    Eigen::Vector3f spread(0, 0, 0);
    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;
        for (int i = 0; i < 3; ++i)
            spread[i] += d[i] * d[i];
    }
    spread[up_axis] = -1.0f;

    int lr_axis = 0;
    float max_spread = -1.0f;
    for (int i = 0; i < 3; ++i)
    {
        if (spread[i] > max_spread)
        {
            max_spread = spread[i];
            lr_axis    = i;
        }
    }
    bool right_is_positive;
    if (x_sign != 0)
    {
        right_is_positive = (x_sign > 0);
    }
    else
    {
        right_is_positive = true;
    }

    output->clear();
    output->resize(4);
    std::vector<bool> filled(4, false);

    for (const auto& p : *input)
    {
        Eigen::Vector3f d = Eigen::Vector3f(p.x, p.y, p.z) - centroid;

        bool is_upper = up_is_positive  ? (d[up_axis] > 0) : (d[up_axis] < 0);
        bool is_right = right_is_positive ? (d[lr_axis] > 0) : (d[lr_axis] < 0);

        int slot = -1;
        if (!is_right &&  is_upper) slot = 0;  // 左上
        if ( is_right &&  is_upper) slot = 1;  // 右上
        if ( is_right && !is_upper) slot = 2;  // 右下
        if (!is_right && !is_upper) slot = 3;  // 左下

        if (slot >= 0)
        {
            output->points[slot] = p;
            filled[slot] = true;
        }
    }

    const char* slot_name[] = {"左上", "右上", "右下", "左下"};
    bool all_filled = true;
    for (int i = 0; i < 4; ++i)
    {
        if (!filled[i])
        {
            std::cerr << "[sortCenters] slot[" << i << "]("
                      << slot_name[i] << ") is empty! "
                      << "Two circles may be in the same quadrant."
                      << std::endl;
            all_filled = false;
        }
    }

    // if (all_filled)
    // {
    //     auto dist = [](const pcl::PointXYZ& a, const pcl::PointXYZ& b)
    //     {
    //         float dx = a.x-b.x, dy = a.y-b.y, dz = a.z-b.z;
    //         return std::sqrt(dx*dx + dy*dy + dz*dz);
    //     };
    //     float w_top    = dist(output->points[0], output->points[1]);
    //     float w_bottom = dist(output->points[3], output->points[2]);
    //     float h_left   = dist(output->points[0], output->points[3]);
    //     float h_right  = dist(output->points[1], output->points[2]);
    //     std::cout << "[sortCenters] Geometry: "
    //               << "w_top="    << std::fixed << std::setprecision(4) << w_top
    //               << " w_bot="   << w_bottom
    //               << " h_left="  << h_left
    //               << " h_right=" << h_right
    //               << std::endl;
    // }
}


void sortPatternCenters(pcl::PointCloud<pcl::PointXYZ>::Ptr pc, pcl::PointCloud<pcl::PointXYZ>::Ptr v, const std::string& axis_mode = "camera")
{
    // 0 -- 1
    // |    |
    // 3 -- 2
    if(pc->size() != 4) 
    {
        RCLCPP_ERROR(rclcpp::get_logger("SortCenters"), "Number of %s center points to be sorted is not 4.", axis_mode.c_str());
        return;
    }
    if (v->empty())
    {
        v->clear();
        v->reserve(4);
    }

    // Check axis mode
    bool is_lidar_mode = (axis_mode == "lidar");

    if (is_lidar_mode)
    {
        for (auto& point : pc->points) 
        {
            float x_new = -point.y;   // LiDAR Y → 相机 -X
            float y_new = -point.z;   // LiDAR Z → 相机 -Y
            float z_new = point.x;    // LiDAR X → 相机  Z

            point.x = x_new;
            point.y = y_new;
            point.z = z_new;
        }
    }

    // Transform points to polar coordinates
    pcl::PointCloud<pcl::PointXYZ>::Ptr spherical_centers(new pcl::PointCloud<pcl::PointXYZ>());
    int top_pt = 0;
    int index = 0;  // Auxiliar index to be used inside loop
    for (pcl::PointCloud<pcl::PointXYZ>::iterator pt = pc->points.begin();
    pt < pc->points.end(); pt++, index++) 
    {
        pcl::PointXYZ spherical_center;
        spherical_center.x = atan2(pt->y, pt->x);  // Horizontal
        spherical_center.y =
        atan2(sqrt(pt->x * pt->x + pt->y * pt->y), pt->z);  // Vertical
        spherical_center.z =
        sqrt(pt->x * pt->x + pt->y * pt->y + pt->z * pt->z);  // Range
        spherical_centers->push_back(spherical_center);

        if (spherical_center.y < spherical_centers->points[top_pt].y) 
        {
            top_pt = index;
        }
    }

    // Compute distances from top-most center to rest of points
    std::vector<double> distances;
    for (int i = 0; i < 4; i++)
    {
        pcl::PointXYZ pt = pc->points[i];
        pcl::PointXYZ upper_pt = pc->points[top_pt];
        distances.push_back(sqrt(pow(pt.x - upper_pt.x, 2) +
            pow(pt.y - upper_pt.y, 2) +
            pow(pt.z - upper_pt.z, 2)));
    }

    // Get indices of closest and furthest points
    int min_dist = (top_pt + 1) % 4, max_dist = top_pt;
    for (int i = 0; i < 4; i++)
    {
        if (i == top_pt) continue;
        if (distances[i] > distances[max_dist])
        {
            max_dist = i;
        }
        if (distances[i] < distances[min_dist])
        {
            min_dist = i;
        }
    }

    // Second highest point shoud be the one whose distance is the median value
    int top_pt2 = 6 - (top_pt + max_dist + min_dist);  // 0 + 1 + 2 + 3 = 6

    // Order upper row centers
    int lefttop_pt = top_pt;
    int righttop_pt = top_pt2;

    if (spherical_centers->points[top_pt].x < spherical_centers->points[top_pt2].x)
    {
        int aux = lefttop_pt;
        lefttop_pt = righttop_pt;
        righttop_pt = aux;
    }

    // Swap indices if target is located in the pi,-pi discontinuity
    double angle_diff = spherical_centers->points[lefttop_pt].x -
    spherical_centers->points[righttop_pt].x;
    if (angle_diff > M_PI - spherical_centers->points[lefttop_pt].x)
    {
        int aux = lefttop_pt;
        lefttop_pt = righttop_pt;
        righttop_pt = aux;
    }

    // Define bottom row centers using lefttop == top_pt as hypothesis
    int leftbottom_pt = min_dist;
    int rightbottom_pt = max_dist;

    // If lefttop != top_pt, swap indices
    if (righttop_pt == top_pt)
    {
        leftbottom_pt = max_dist;
        rightbottom_pt = min_dist;
    }

    // Fill vector with sorted centers
    v->push_back(pc->points[lefttop_pt]);
    v->push_back(pc->points[righttop_pt]);
    v->push_back(pc->points[rightbottom_pt]);
    v->push_back(pc->points[leftbottom_pt]);

    if (is_lidar_mode) 
    {
        for (auto& point : v->points)
        {
            float x_new = point.z;  
            float y_new = -point.x; 
            float z_new = -point.y;
            point.x = x_new;
            point.y = y_new;
            point.z = z_new;
        }
    }

    return;
}


void alignPointCloud(const pcl::PointCloud<pcl::PointXYZ>::Ptr& in, pcl::PointCloud<pcl::PointXYZ>::Ptr& out, const Eigen::Matrix4f& T)
{
    out->clear();
    for (const auto& p : in->points)
    {
        Eigen::Vector4f h(p.x, p.y, p.z, 1.0f);
        Eigen::Vector4f r = T * h;
        out->push_back(pcl::PointXYZ(r(0), r(1), r(2)));
    }

    return;
}

double computeRMSE(const pcl::PointCloud<pcl::PointXYZ>::Ptr& c1, const pcl::PointCloud<pcl::PointXYZ>::Ptr& c2)
{
    if (c1->size() != c2->size()) return -1.0;

    double sum = 0.0;
    for (size_t i = 0; i < c1->size(); ++i)
    {
        double dx = c1->points[i].x - c2->points[i].x;
        double dy = c1->points[i].y - c2->points[i].y;
        double dz = c1->points[i].z - c2->points[i].z;
        sum += dx*dx + dy*dy + dz*dz;
    }
    return std::sqrt(sum / c1->size());
}

float computeReprojRMSE(const pcl::PointCloud<pcl::PointXYZ>::Ptr& lidar_centers, const pcl::PointCloud<pcl::PointXYZ>::Ptr& qr_centers,
                        const Eigen::Matrix4f& T, const cv::Mat& K, const cv::Mat& D, bool verbose = false)
{
    float sum_sq = 0.0f;
    int n = (int)lidar_centers->size();
    for (int i = 0; i < n; i++)
    {
        //lidar centers → camera → pixel
        Eigen::Vector4f pl(lidar_centers->points[i].x,
                        lidar_centers->points[i].y,
                        lidar_centers->points[i].z, 1.0f);
        Eigen::Vector4f pc = T * pl;
        std::vector<cv::Point3f> lpt = {cv::Point3f(pc(0), pc(1), pc(2))};
        std::vector<cv::Point2f> lpx;
        cv::projectPoints(lpt, cv::Vec3d(0,0,0), cv::Vec3d(0,0,0), K, D, lpx);
        // QR centers（camera）→ pixel
        std::vector<cv::Point3f> qpt = {cv::Point3f(qr_centers->points[i].x, qr_centers->points[i].y, qr_centers->points[i].z)};
        std::vector<cv::Point2f> qpx;
        cv::projectPoints(qpt, cv::Vec3d(0,0,0), cv::Vec3d(0,0,0), K, D, qpx);
        float du = lpx[0].x - qpx[0].x;
        float dv = lpx[0].y - qpx[0].y;
        float err = std::sqrt(du*du + dv*dv);
        sum_sq += err * err;
        if (verbose)
        {
            std::string pfx = " Circle[" + std::to_string(i) + "]";
            RCLCPP_INFO(rclcpp::get_logger("Reprojection"), "%s QR:(%f, %f), LiDAR:(%f, %f), Errpr: %f px", pfx.c_str(), qpx[0].x, qpx[0].y, lpx[0].x, lpx[0].y, err);
        }
    }
    return std::sqrt(sum_sq / n);
}

void projectPointCloudToImage(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, const Eigen::Matrix4f& T, const cv::Mat& K, const cv::Mat& D, const cv::Mat& image, pcl::PointCloud<pcl::PointXYZRGB>::Ptr& out)
{
    out->clear(); out->reserve(cloud->size());
    cv::Mat undist;
    cv::undistort(image, undist, K, D);
    cv::Mat rvec = cv::Mat::zeros(3,1,CV_32F);
    cv::Mat tvec = cv::Mat::zeros(3,1,CV_32F);
    cv::Mat zD   = cv::Mat::zeros(5,1,CV_32F);
    std::vector<cv::Point3f> op(1); std::vector<cv::Point2f> ip(1);
    for (const auto& p : *cloud)
    {
        Eigen::Vector4f h(p.x,p.y,p.z,1.f); Eigen::Vector4f r = T*h;

        if (r(2) < 0) continue;

        op[0] = cv::Point3f(r(0),r(1),r(2));
        cv::projectPoints(op, rvec, tvec, K, zD, ip);
        int u=(int)ip[0].x, v=(int)ip[0].y;
        if (u>=0 && u<undist.cols && v>=0 && v<undist.rows)
        {
            cv::Vec3b c = undist.at<cv::Vec3b>(v,u);
            pcl::PointXYZRGB cp;
            cp.x=r(0); cp.y=r(1); cp.z=r(2);
            cp.r=c[2]; cp.g=c[1]; cp.b=c[0];
            out->push_back(cp);
        }
    }

    return;
}

void saveCalibrationResults(const Params& params, const Eigen::Matrix4f& T, const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& colored_cloud, const cv::Mat& img, const std::string& name)
{
    if (colored_cloud->empty())
    {
        RCLCPP_ERROR(rclcpp::get_logger("saveCalibrationResults"), "Colored pcd is empty!");
        return;
    }
    std::string dir = params.output_path;
    if (dir.back() != '/') dir += '/';
    //多样本只需要保存一次外参文件，用同名重复保存覆盖
    std::string calib_file = "";
    bool ifSaveQr = true;
    if(name.find("multi") != std::string::npos)
    {
        calib_file = dir + "calib_result_multi.txt";
        ifSaveQr = false;
    }
    else
    {
        calib_file = dir + "calib_result_" + name + ".txt";
    }
    std::ofstream f(calib_file);
    if (f.is_open())
    {
        f << "# FAST-LIVO2 calibration format\n";
        f << "cam_model: Pinhole\ncam_width: " << img.cols
        << "\ncam_height: " << img.rows << "\nscale: 1.0\n";
        f << "cam_fx: " << params.fx << "\ncam_fy: " << params.fy << "\n";
        f << "cam_cx: " << params.cx << "\ncam_cy: " << params.cy << "\n";
        f << "cam_d0: " << params.k1 << "\ncam_d1: " << params.k2 << "\n";
        f << "cam_d2: " << params.p1 << "\ncam_d3: " << params.p2 << "\n";
        f << "\nRcl: [" << std::fixed << std::setprecision(6);
        for (int r=0;r<3;r++)
        {
            f << (r==0?"":" ") << std::setw(10) << T(r,0) << ", "
                << std::setw(10) << T(r,1) << ", "
                << std::setw(10) << T(r,2) << (r<2?",\n":"]\n");
        }
        f << "\nPcl: [" << std::setw(10) << T(0,3) << ", "
        << std::setw(10) << T(1,3) << ", " << std::setw(10) << T(2,3) << "]\n";
        f.close();
        RCLCPP_INFO(rclcpp::get_logger("SaveCalibrationResults"), "Calibration result saved: %s", calib_file.c_str());
    }
    pcl::io::savePCDFileASCII(dir + "colored_cloud_" + name + ".pcd", *colored_cloud);
    if(ifSaveQr)
    {
        cv::imwrite(dir + "qr_detect_" + name + ".png", img);
    }
    
    return;
}


class Square
{
    pcl::PointXYZ _center;
    std::vector<pcl::PointXYZ> _cands;
    float _w, _h, _diag;
public:
    Square(std::vector<pcl::PointXYZ> c, float w, float h) : _cands(c), _w(w), _h(h), _diag(sqrt(w*w+h*h))
    {
        for (auto& p:c){_center.x+=p.x;_center.y+=p.y;_center.z+=p.z;}
        _center.x/=c.size();_center.y/=c.size();_center.z/=c.size();
    }

    float dist(pcl::PointXYZ a,pcl::PointXYZ b)
    {
        return sqrt(pow(a.x-b.x, 2)+pow(a.y-b.y, 2)+pow(a.z-b.z, 2));
    }

    bool is_valid()
    {
        auto cc = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        for (auto& p:_cands)
        {
            cc->push_back(p);
            float d=dist(_center,p);
            if(fabs(d-_diag/2.) / (_diag/2.) > GEOMETRY_TOLERANCE) return false;
        }
        auto sc = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        Eigen::Vector3f world_up(0, -1, 0); //camera
        sortCenters(cc, sc, world_up);
        //sortPatternCenters(cc, sc, "camera");
        float perim = 0;
        for(int i = 0;i < (int)sc->size();i++)
        {
            float d=dist(sc->points[i], sc->points[(i+1) % sc->size()]);
            if(i%2)
            {
                if(fabs(d-_h) / _h > GEOMETRY_TOLERANCE)
                    return false;
            }
            else
            {
                if(fabs(d-_w) / _w > GEOMETRY_TOLERANCE)
                    return false;
            }
            perim+=d;
        }

        if(fabs((perim- 2*_w - 2*_h) / (2*_w + 2*_h)) > GEOMETRY_TOLERANCE)
            return false;

        return true;
    }
};

#endif