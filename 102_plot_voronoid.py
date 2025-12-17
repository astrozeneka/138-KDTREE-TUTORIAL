
from glob import glob
from os.path import basename

if __name__ == '__main__':
    sample_list_datas = glob("m2_tumprol_data/*.csv")
    sample_list_datas = [(basename(f).replace('.csv', '').replace('XX', ''), f) for f in sample_list_datas]
    sample_list_datas = [(next(iter(glob(f"../127-GEOJSON-TUTORIAL/geojson/*{slug}*"))), slug, data_file) for slug, data_file in sample_list_datas]
    for geojson_file, slug, data_file in sample_list_datas:
        print(f"Processing {slug} with geojson {geojson_file} and data {data_file}")
        print()
